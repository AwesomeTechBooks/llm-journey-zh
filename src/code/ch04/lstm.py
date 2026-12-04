"""第 4 章的字符级 LSTM：训练、手算门值、找句长计数单元。

PyTorch 的 nn.LSTM 把四个门的权重按 i、f、g、o 的顺序叠在一起。这里的
manual_gates() 用同一组权重一步步重算，先和 nn.LSTM 的输出对齐，再拿它看门值。
"""
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import poems, train


class CharLSTM(nn.Module):
    def __init__(self, V, emb=128, hid=256, ctx=128):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, V)
        self.cfg = SimpleNamespace(ctx=ctx)
        self.hid = hid

    def forward(self, x, y=None):
        h, _ = self.lstm(self.emb(x))                       # [B, T, H]
        logits = self.out(h)                                # [B, T, V]
        if y is None:
            return logits, None, None
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        self.last_lm_loss = loss.detach()
        return logits, loss, None

    @torch.no_grad()
    def generate(self, prompt, max_new=64, temperature=0.8, top_k=20):
        """从 prompt（id 列表）接着写，遇到 <eos> 停。"""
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


def manual_gates(model, x, return_lists=False):
    """按 nn.LSTM 的权重手算每一步的门和状态。

    返回 dict：i、f、g、o、c、h，每个都是 [T, B, H]。
    """
    layer = getattr(model, "lstm", None) or model.rnn
    W_ih, W_hh = layer.weight_ih_l0, layer.weight_hh_l0
    b = layer.bias_ih_l0 + layer.bias_hh_l0
    e = model.emb(x)                                        # [B, T, E]
    B, T, _ = e.shape
    H = getattr(model, "hid", layer.hidden_size)
    h = torch.zeros(B, H, device=x.device)
    c = torch.zeros(B, H, device=x.device)
    out = {k: [] for k in ["i", "f", "g", "o", "c", "h"]}
    # ANCHOR: gates
    for t in range(T):
        gates = F.linear(e[:, t], W_ih, b) + F.linear(h, W_hh)
        i, f, g, o = gates.chunk(4, dim=-1)          # nn.LSTM 的顺序：i、f、g、o
        i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
        c = f * c + i * g                            # 加法通道
        h = o * torch.tanh(c)
    # ANCHOR_END: gates
        for k, v in zip("ifgo", (i, f, g, o)):
            out[k].append(v)
        out["c"].append(c)
        out["h"].append(h)
    if return_lists:
        return out
    return {k: torch.stack(v) for k, v in out.items()}


def manual_gru(model, x):
    """按 nn.GRU 的权重手算更新门 z、重置门 r 和新状态候选 n；返回 [T, B, H]。"""
    layer = getattr(model, "gru", None) or model.rnn
    W_ih, W_hh = layer.weight_ih_l0, layer.weight_hh_l0
    b_ih, b_hh = layer.bias_ih_l0, layer.bias_hh_l0
    e = model.emb(x)
    B, T, _ = e.shape
    H = getattr(model, "hid", layer.hidden_size)
    h = torch.zeros(B, H, device=x.device)
    out = {k: [] for k in ["r", "z", "n", "h"]}
    # ANCHOR: gru_gates
    for t in range(T):
        gi = F.linear(e[:, t], W_ih, b_ih)
        gh = F.linear(h, W_hh, b_hh)
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])              # 重置门
        z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])    # 更新门
        n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = (1 - z) * n + z * h
    # ANCHOR_END: gru_gates
        out["r"].append(r)
        out["z"].append(z)
        out["n"].append(n)
        out["h"].append(h)
    return {k: torch.stack(v) for k, v in out.items()}


@torch.no_grad()
def check_manual(model, x):
    """随机权重上验证手算和 PyTorch 的输出一致；返回最大绝对误差。"""
    old1, old2 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        h, _ = model.lstm(model.emb(x))
        m = manual_gates(model, x)["h"].permute(1, 0, 2)   # [T,B,H] → [B,T,H]
        return (h - m).abs().max().item()
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old1, old2


def lm_eval(model, tokens, ctx=128, batch_size=64, batches_n=20, seed=1234):
    """和 common.train.lm_eval 相同的窗口和算法：20 批 × 64 段 × 128 字。"""
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    total = 0.0
    with torch.no_grad():
        for _ in range(batches_n):
            x, y = train.lm_batches(tokens, batch_size, ctx, g)
            _, loss, _ = model(x, y)
            total += float(model.last_lm_loss)
    model.train(was)
    return total / batches_n


PUNCT = set("，。！？；、：\n")


def line_positions(tokens):
    """每个字在“这一句”里的位置：标点之后从 0 重新数。"""
    pos, out = 0, []
    for ch in tokens:
        if ch in PUNCT:
            out.append(pos)
            pos = 0
        else:
            out.append(pos)
            pos += 1
    return out


def find_line_unit(h, tokens):
    """在隐状态里找“句长计数”单元：取值随句内位置下降得最明显的那个维度。

    h: [T, H]（一个样本），tokens: 长度 T 的字符串列表。返回（维度, 相关系数）。
    """
    pos = torch.tensor(line_positions(tokens), dtype=torch.float32)
    pos = (pos - pos.mean()) / (pos.std() + 1e-6)
    x = (h - h.mean(0)) / (h.std(0) + 1e-6)
    r = (x * pos[:, None]).mean(0)
    j = int(r.argmin())
    return j, float(r[j])


def gate_strip(model, tokens, poem_ids, unit):
    """返回 strip 需要的四条轨道：三个门的均值、句长单元。"""
    x = torch.tensor([poem_ids], device=next(model.parameters()).device)
    g = manual_gates(model, x)
    return {
        "forget": g["f"][:, 0].mean(-1).tolist(),
        "input": g["i"][:, 0].mean(-1).tolist(),
        "output": g["o"][:, 0].mean(-1).tolist(),
        "unit": g["h"][:, 0, unit].tolist(),
    }
