"""Muon 优化器：对 2D 隐藏层权重用 Newton-Schulz 迭代近似正交化，其余参数用 AdamW。

实现按 Liu 等人 2025（Muon is Scalable for LLM Training）的公式：
- 动量（Nesterov）后做 5 步五次多项式 Newton-Schulz 迭代（a=3.4445, b=-4.7750, c=2.0315）
- 乘以 0.2 * sqrt(max(A, B)) 对齐 AdamW 的更新幅度，从而共用学习率和解耦权重衰减
"""
import math

import torch


# ANCHOR: newton_schulz
def newton_schulz(G, steps=5):
    """用 5 步多项式迭代把二维矩阵 G 的奇异值拉向 1（近似正交化）。"""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T                                        # [min, max]，减小 X @ X.T 的尺寸
    X = X / (X.norm() + 1e-7)                          # 归一化，保证奇异值 <= 1
    for _ in range(steps):
        A = X @ X.T                                    # [min, min]
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)
# ANCHOR_END: newton_schulz


class Muon(torch.optim.Optimizer):
    """混合优化器：隐藏层 2D 权重走 Muon，嵌入/输出层和 1D 参数走 AdamW。"""

    def __init__(self, model, lr=1e-3, momentum=0.95, weight_decay=0.1, ns_steps=5,
                 betas=(0.9, 0.95), eps=1e-8):
        muon_params, adam_decay, adam_no_decay = [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim == 2 and not name.startswith(("tok.", "pos.", "head.")):
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_no_decay.append(p)

        groups = [
            {"params": muon_params, "lr": lr, "weight_decay": weight_decay, "use_muon": True},
            {"params": adam_decay, "lr": lr, "weight_decay": weight_decay, "use_muon": False},
            {"params": adam_no_decay, "lr": lr, "weight_decay": 0.0, "use_muon": False},
        ]
        super().__init__(groups, {"lr": lr})
        self.momentum = momentum
        self.ns_steps = ns_steps
        use_fused = any(p.is_cuda for p in adam_decay + adam_no_decay)
        self._adam = torch.optim.AdamW(
            [{"params": adam_decay, "weight_decay": weight_decay},
             {"params": adam_no_decay, "weight_decay": 0.0}],
            lr=lr, betas=betas, eps=eps, fused=use_fused,
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        # ANCHOR: muon_update
        for g in self.param_groups:
            if not g["use_muon"]:
                continue
            lr, wd = g["lr"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.setdefault("momentum_buffer", torch.zeros_like(p.grad))
                buf.mul_(self.momentum).add_(p.grad)
                g_in = buf.mul(self.momentum).add(p.grad)      # Nesterov 动量
                orth = newton_schulz(g_in, steps=self.ns_steps)
                scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd:
                    p.mul_(1.0 - lr * wd)                      # 解耦权重衰减
                p.add_(orth, alpha=-lr * scale)
        # ANCHOR_END: muon_update

        # 同步 train_lm 写进 param_groups 的学习率，再更新 AdamW 负责的参数
        for src, dst in zip(self.param_groups[1:], self._adam.param_groups):
            dst["lr"] = src["lr"]
        self._adam.step()
        return loss
