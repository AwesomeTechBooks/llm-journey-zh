"""第 4 章的字符级 GRU：结构和手算门值与 LSTM 对照。"""
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import poems
from lstm import lm_eval, manual_gru


class CharGRU(nn.Module):
    def __init__(self, V, emb=128, hid=256, ctx=128):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, V)
        self.cfg = SimpleNamespace(ctx=ctx)
        self.hid = hid

    def forward(self, x, y=None):
        h, _ = self.gru(self.emb(x))
        logits = self.out(h)
        if y is None:
            return logits, None, None
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        self.last_lm_loss = loss.detach()
        return logits, loss, None

    @torch.no_grad()
    def generate(self, prompt, max_new=64, temperature=0.8, top_k=20):
        ids = list(prompt)
        for _ in range(max_new):
            x = torch.tensor([ids[-self.cfg.ctx:]], device=next(self.parameters()).device)
            logits, _, _ = self(x)
            p = F.softmax(logits[0, -1] / temperature, dim=-1)
            top = p.topk(min(top_k, p.numel()))
            j = torch.multinomial(top.values, 1)
            ids.append(int(top.indices[j]))
            if ids[-1] == poems.vocab().eos:
                break
        return ids


@torch.no_grad()
def check_manual(model, x):
    """随机权重上验证手算 GRU 和 PyTorch 的输出一致；返回最大绝对误差。"""
    old1, old2 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        h, _ = model.gru(model.emb(x))
        m = manual_gru(model, x)["h"].permute(1, 0, 2)
        return (h - m).abs().max().item()
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old1, old2


def gate_strip(model, poem_ids):
    x = torch.tensor([poem_ids], device=next(model.parameters()).device)
    g = manual_gru(model, x)
    return {"update": g["z"][:, 0].mean(-1).tolist(),
            "reset": g["r"][:, 0].mean(-1).tolist()}
