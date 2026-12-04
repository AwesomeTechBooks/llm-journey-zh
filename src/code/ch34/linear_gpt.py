"""第 34 章共用模块：线性注意力（并行、循环、分块）与线性注意力诗 GPT。

把 common.gpt.Attention 替换成 LinearAttention，保留完全相同的 q/k/v/o 权重名与形状，
方便用同一份初始权重与同一套 train_lm 配方做公平对照。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.gpt import GPT, GPTConfig


# ANCHOR: linear_parallel
def feature_map(x):
    """核特征映射 φ(x) = elu(x) + 1，保证输出严格为正（Katharopoulos 2020）。"""
    return F.elu(x) + 1.0


def linear_attn_parallel(q, k, v, eps=1e-6):
    """因果线性注意力的并行形式：先算 T×T 核相似度下三角再乘 V。q/k/v: [B, H, T, hd]。"""
    qf, kf, vf = feature_map(q.float()), feature_map(k.float()), v.float()
    sim = (qf @ kf.transpose(-2, -1)).tril()                     # [B, H, T, T]
    den = sim.sum(dim=-1, keepdim=True).clamp(min=eps)           # [B, H, T, 1]
    return ((sim @ vf) / den).to(q.dtype)
# ANCHOR_END: linear_parallel


# ANCHOR: linear_recurrent
def linear_attn_recurrent(q, k, v, eps=1e-6, normalize=True):
    """因果线性注意力的循环（RNN）形式：每步维护固定状态 S [B,H,hd,hd] 与分母 z [B,H,hd]。"""
    B, H, T, hd = q.shape
    qf, kf, vf = feature_map(q.float()), feature_map(k.float()), v.float()
    S = torch.zeros(B, H, hd, hd, device=q.device, dtype=torch.float32)
    z = torch.zeros(B, H, hd, device=q.device, dtype=torch.float32)
    outs = []
    for t in range(T):
        qt, kt, vt = qf[:, :, t], kf[:, :, t], vf[:, :, t]       # [B, H, hd]
        S = S + kt.unsqueeze(-1) * vt.unsqueeze(-2)              # 累加外积 φ(k_t) v_t^T
        z = z + kt                                               # 累加分母状态
        num = torch.einsum("bhd,bhdm->bhm", qt, S)               # [B, H, hd]
        den = (qt * z).sum(dim=-1, keepdim=True).clamp(min=eps) if normalize else 1.0
        outs.append(num / den)
    return torch.stack(outs, dim=2).to(q.dtype)
# ANCHOR_END: linear_recurrent


# ANCHOR: linear_chunk
def linear_attn_chunked(q, k, v, chunk_size=64, eps=1e-6):
    """分块因果线性注意力：块内并行、块间传固定状态 S 和 z，时间与显存都随 T 线性增长。"""
    B, H, T, hd = q.shape
    S = torch.zeros(B, H, hd, hd, device=q.device, dtype=torch.float32)
    z = torch.zeros(B, H, hd, device=q.device, dtype=torch.float32)
    outs = []
    for s in range(0, T, chunk_size):
        qc = feature_map(q[:, :, s:s + chunk_size].float())      # [B, H, C, hd]
        kc = feature_map(k[:, :, s:s + chunk_size].float())
        vc = v[:, :, s:s + chunk_size].float()
        sim = (qc @ kc.transpose(-2, -1)).tril()                 # [B, H, C, C]
        num = qc @ S + sim @ vc                                  # 历史状态 + 块内因果
        den = (qc * z.unsqueeze(-2)).sum(dim=-1, keepdim=True) + sim.sum(dim=-1, keepdim=True)
        outs.append((num / den.clamp(min=eps)).to(q.dtype))
        S = S + kc.transpose(-2, -1) @ vc                        # 更新跨块状态
        z = z + kc.sum(dim=-2)
    return torch.cat(outs, dim=2)
# ANCHOR_END: linear_chunk


class LinearAttention(nn.Module):
    """把 common.gpt.Attention 里的 softmax 注意力换成核线性注意力，参数名保持一致。"""

    def __init__(self, cfg, chunk_size=64, eps=1e-6):
        super().__init__()
        self.cfg = cfg
        self.hd = cfg.d // cfg.n_head
        self.chunk_size = chunk_size
        self.eps = eps
        self.q = nn.Linear(cfg.d, cfg.n_head * self.hd, bias=cfg.bias)
        self.k = nn.Linear(cfg.d, cfg.n_kv_head * self.hd, bias=cfg.bias)
        self.v = nn.Linear(cfg.d, cfg.n_kv_head * self.hd, bias=cfg.bias)
        self.o = nn.Linear(cfg.d, cfg.d, bias=cfg.bias)

    # ANCHOR: linear_forward
    def forward(self, x, rope=None, cache=None, return_attn=False, start=0):
        B, T, _ = x.shape
        H, Hkv, hd = self.cfg.n_head, self.cfg.n_kv_head, self.hd
        q = self.q(x).view(B, T, H, hd).transpose(1, 2)          # [B, H, T, hd]
        k = self.k(x).view(B, T, Hkv, hd).transpose(1, 2)
        v = self.v(x).view(B, T, Hkv, hd).transpose(1, 2)
        if rope is not None:
            raise ValueError("elu+1 核映射与 RoPE 不兼容，请改用 learned 或 sin 位置编码")
        if cache is not None:
            raise NotImplementedError("LinearAttention 未实现推理缓存，请设 use_cache=False")
        if Hkv != H:
            k = k.repeat_interleave(H // Hkv, dim=1)
            v = v.repeat_interleave(H // Hkv, dim=1)
        if T <= self.chunk_size:
            y = linear_attn_parallel(q, k, v, eps=self.eps)
        else:
            y = linear_attn_chunked(q, k, v, chunk_size=self.chunk_size, eps=self.eps)
        return self.o(y.transpose(1, 2).reshape(B, T, H * hd)), None
    # ANCHOR_END: linear_forward


def make_linear_gpt(cfg, copy_from=None, chunk_size=64):
    """构造与 common.gpt.GPT 同配置的线性注意力版本；传入 copy_from 可逐项复制初值。"""
    if isinstance(cfg, dict):
        cfg = GPTConfig(**cfg)
    model = GPT(cfg)
    for blk in model.blocks:
        blk.attn = LinearAttention(cfg, chunk_size=chunk_size)
    if copy_from is not None:
        model.load_state_dict(copy_from.state_dict())
    return model
