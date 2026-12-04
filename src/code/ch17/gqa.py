"""第 17 章用的 GQA 注意力：把 K/V 直接按 H_kv 组交给 SDPA，不先复制成 H 份。

公共 `common/gpt.py` 的 `Attention` 在 `Hkv != H` 时会 `repeat_interleave`，
decode 时仍然按 H 个头读写 K/V；这里改成 `enable_gqa=True`，让 SDPA 自己处理分组，
用于 17.3 的 GQA/MQA 速度对照。参数名和形状与 `Attention` 完全相同。
"""
import math

import torch
import torch.nn.functional as F

from common.gpt import Attention, apply_rope, build


class GQAAttention(Attention):
    def forward(self, x, rope=None, cache=None, return_attn=False, start=0):
        B, T, _ = x.shape
        H, Hkv, hd = self.cfg.n_head, self.cfg.n_kv_head, self.hd
        q = self.q(x).view(B, T, H, hd).transpose(1, 2)
        k = self.k(x).view(B, T, Hkv, hd).transpose(1, 2)
        v = self.v(x).view(B, T, Hkv, hd).transpose(1, 2)
        T0 = start if cache is None or "k" not in cache else cache["k"].shape[2]
        if rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos[T0:T0 + T], sin[T0:T0 + T])
            k = apply_rope(k, cos[T0:T0 + T], sin[T0:T0 + T])
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        causal = self.cfg.causal
        scale = 1.0 / math.sqrt(hd) if self.cfg.attn_scale else 1.0
        if return_attn:                                # 只有画注意力权重时才复制，测速不走这条路
            kr = k.repeat_interleave(H // Hkv, dim=1) if Hkv != H else k
            vr = v.repeat_interleave(H // Hkv, dim=1) if Hkv != H else v
            att = (q @ kr.transpose(-2, -1)) * scale
            if causal:
                mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
                att = att.masked_fill(~mask, float("-inf"))
            att = att.softmax(-1)
            y = att @ vr
        else:
            att = None
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=causal and T == S and T > 1, scale=scale,
                dropout_p=self.drop if self.training else 0.0,
                enable_gqa=Hkv != H)
        y = y.transpose(1, 2).reshape(B, T, H * hd)
        return self.o(y), att


def build_gqa_gpt(cfg):
    """建一个公共诗 GPT，再把每层注意力换成不复制 K/V 的 GQA 版本（权重逐项照搬）。"""
    model = build(cfg)
    for blk in model.blocks:
        att = GQAAttention(cfg)
        att.load_state_dict(blk.attn.state_dict())
        att.train(blk.attn.training)
        blk.attn = att
    return model
