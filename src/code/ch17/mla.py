"""第 17 章简化版 MLA（Multi-head Latent Attention）：把 K、V 联合压缩成一个潜向量。

为聚焦“潜向量缓存 + 矩阵吸收”，这里配合 learned 位置编码、不做 DeepSeek-V2 的解耦 RoPE。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.gpt import build


class SimplifiedMLA(nn.Module):
    """把 K、V 先降维到 d_c 维潜向量 c，只缓存 c；推理时把 W_UK 并入 W_Q、W_UV 并入 W_O。"""

    def __init__(self, cfg, d_c=64):
        super().__init__()
        self.cfg = cfg
        self.hd = cfg.d // cfg.n_head
        self.d_c = d_c
        self.q = nn.Linear(cfg.d, cfg.n_head * self.hd, bias=cfg.bias)
        self.w_dkv = nn.Linear(cfg.d, d_c, bias=False)
        self.w_uk = nn.Linear(d_c, cfg.n_head * self.hd, bias=False)
        self.w_uv = nn.Linear(d_c, cfg.n_head * self.hd, bias=False)
        self.o = nn.Linear(cfg.d, cfg.d, bias=cfg.bias)
        self.drop = cfg.dropout
        self.absorb = False
        self._w_q_abs = None
        self._b_q_abs = None
        self._w_o_abs = None

    # ANCHOR: mla_absorb
    @torch.no_grad()
    def prepare_absorb(self):
        """推理前一次性合并：W_Q_abs = W_UKᵀ W_Q，W_O_abs = W_O W_UV。"""
        H, hd, dc, d = self.cfg.n_head, self.hd, self.d_c, self.cfg.d
        w_q = self.q.weight.view(H, hd, d)                             # [H, hd, d]
        w_uk = self.w_uk.weight.view(H, hd, dc)                        # [H, hd, dc]
        w_uv = self.w_uv.weight.view(H, hd, dc)                        # [H, hd, dc]
        w_o = self.o.weight.view(d, H, hd)                             # [d, H, hd]
        self._w_q_abs = torch.einsum("hkc,hkd->hcd", w_uk, w_q).reshape(H * dc, d).contiguous()
        self._b_q_abs = (None if self.q.bias is None else
                         torch.einsum("hkc,hk->hc", w_uk, self.q.bias.view(H, hd)).reshape(H * dc).contiguous())
        self._w_o_abs = torch.einsum("dhk,hkc->dhc", w_o, w_uv).reshape(d, H * dc).contiguous()
    # ANCHOR_END: mla_absorb

    # ANCHOR: mla_forward
    def forward(self, x, rope=None, cache=None, return_attn=False, start=0):
        B, T, _ = x.shape
        H, hd, dc = self.cfg.n_head, self.hd, self.d_c
        c = self.w_dkv(x)                                              # [B, T, dc]
        if cache is not None:
            c = torch.cat([cache["c"], c], dim=1) if "c" in cache else c
            cache["c"] = c                                             # 只缓存潜向量 [B, S, dc]
        S, scale = c.shape[1], 1.0 / math.sqrt(hd)
        causal = self.cfg.causal and T == S and T > 1
        if self.absorb and not self.training:
            if self._w_q_abs is None:
                self.prepare_absorb()
            q_lat = F.linear(x, self._w_q_abs, self._b_q_abs).view(B, T, H, dc).transpose(1, 2)
            c_kv = c.unsqueeze(1)                                      # [B, 1, S, dc] 全部头共享
            y_lat = F.scaled_dot_product_attention(
                q_lat, c_kv, c_kv, is_causal=causal, scale=scale, enable_gqa=True)
            return F.linear(y_lat.transpose(1, 2).reshape(B, T, H * dc), self._w_o_abs, self.o.bias), None
        q = self.q(x).view(B, T, H, hd).transpose(1, 2)                # 朴素版：每步还原全部 K、V
        k = self.w_uk(c).view(B, S, H, hd).transpose(1, 2)
        v = self.w_uv(c).view(B, S, H, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, scale=scale,
            dropout_p=self.drop if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, T, H * hd)), None
    # ANCHOR_END: mla_forward


def build_mla_gpt(cfg, d_c=64):
    """基于公共 GPT 结构，把每层注意力换成 SimplifiedMLA，保持其余部件和初始化一致。"""
    model = build(cfg)
    for blk in model.blocks:
        blk.attn = SimplifiedMLA(cfg, d_c=d_c)
        blk.attn.apply(model._init)
        nn.init.normal_(blk.attn.o.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
    return model


def set_absorb(model, enabled):
    """切换所有 MLA 层是否启用矩阵吸收；打开时一次性合并权重。"""
    for blk in model.blocks:
        if isinstance(blk.attn, SimplifiedMLA):
            blk.attn.absorb = enabled
            if enabled:
                blk.attn.prepare_absorb()
            else:
                blk.attn._w_q_abs = blk.attn._b_q_abs = blk.attn._w_o_abs = None
