"""第 7 章的自注意力：显式算出 [B, H, T, T] 的权重，方便量熵、画图。

训练用的模型是 common/gpt.py（它内部换成 SDPA），这里的小模块只负责
“同一句话的三个投影 → 打分 → 遮未来 → 加权”这段公式，以及两个探针。
"""
import math

import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head, self.hd = n_head, d // n_head
        self.wq, self.wk, self.wv = (nn.Linear(d, d) for _ in range(3))

    # ANCHOR: core
    def forward(self, x, scale=True, causal=True):
        B, T, d = x.shape
        H, hd = self.n_head, self.hd
        q = self.wq(x).view(B, T, H, hd).transpose(1, 2)        # [B, H, T, hd]
        k = self.wk(x).view(B, T, H, hd).transpose(1, 2)
        v = self.wv(x).view(B, T, H, hd).transpose(1, 2)
        e = q @ k.transpose(-2, -1) / (hd ** 0.5 if scale else 1.0)   # [B, H, T, T]
        if causal:
            future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            e = e.masked_fill(future, float("-inf"))           # 上三角：不许看右边
        a = e.softmax(-1)                                      # 每一行加起来是 1
        y = (a @ v).transpose(1, 2).reshape(B, T, d)           # [B, T, d]
        return y, a
    # ANCHOR_END: core


def entropy(a, start=0):
    """注意力权重的平均熵（nat）。a: [..., T, S]，只在最后一维上算；start 跳过前几个位置。"""
    p = a.clamp_min(1e-12)
    h = -(p * p.log()).sum(-1)
    return h[..., start:].mean()


def qk_norm(model, layer=0):
    """一层里 q、k 两个权重矩阵合起来的 Frobenius 范数。"""
    attn = model.blocks[layer].attn
    return torch.sqrt(attn.q.weight.pow(2).sum() + attn.k.weight.pow(2).sum())


def synth_entropy(d, T=128, trials=20, scale=True, seed=0):
    """随机 Q/K（每个元素 N(0,1)）的 softmax 熵：看它随每个头的维度 d 怎么变。"""
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(trials):
        q, k = torch.randn(T, d, generator=g), torch.randn(T, d, generator=g)
        e = q @ k.T / (math.sqrt(d) if scale else 1.0)
        vals.append(entropy(e.softmax(-1)))
    return float(torch.stack(vals).mean())


def causal_mask(T, device="cpu"):
    """因果掩码：第 i 行只能看 0..i。返回 1/0 的 [T, T]。"""
    return torch.ones(T, T, device=device).tril().tolist()


def full_mask(T, device="cpu"):
    return torch.ones(T, T, device=device).tolist()
