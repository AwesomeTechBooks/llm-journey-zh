"""第 3 章的模型：字符级 RNN 语言模型，以及隐状态分析用的小函数。

    CharRNN: 嵌入 128 → 一层 nn.RNN（隐层 256）→ 输出 5,984 个分数
    reset_every: 0 表示正常带着 h 走；1 表示每读一个字前把 h 清零（3.5 节的“弄坏它”）

训练循环用 common.train.fit；这里只放模型、生成和读隐状态。
"""
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharRNN(nn.Module):
    def __init__(self, vocab_size, emb=128, hid=256, ctx=128, reset_every=0):
        super().__init__()
        self.cfg = SimpleNamespace(ctx=ctx, vocab=vocab_size, emb=emb, hid=hid)
        self.emb = nn.Embedding(vocab_size, emb)
        self.rnn = nn.RNN(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, vocab_size)
        self.reset_every = reset_every
        self.last_lm_loss = None

    # ANCHOR: forward
    def forward(self, x, y=None):
        e = self.emb(x)                         # [B, T, 128]
        if self.reset_every:
            o = self._chunked(e)                # 每 k 个字从 h=0 重新开始
        else:
            o, _ = self.rnn(e)                  # [B, T, 256]：每一步的 h_t，不是最后一个 h_n
        logits = self.out(o)                    # [B, T, V]
        if y is None:
            return logits, None, None
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        self.last_lm_loss = loss.detach()
        return logits, loss, None
    # ANCHOR_END: forward

    def _chunked(self, e):
        """把序列切成 k 个一段，每段都从 h=0 开始跑；k=1 时 W_h h 恒为 0，直接算 tanh(W_x x + b)。"""
        k = self.reset_every
        parts = []
        for a in range(0, e.shape[1], k):
            seg = e[:, a:a + k]
            if k == 1:
                bias = self.rnn.bias_ih_l0 + self.rnn.bias_hh_l0
                parts.append(torch.tanh(F.linear(seg, self.rnn.weight_ih_l0, bias)))
            else:
                o, _ = self.rnn(seg)
                parts.append(o)
        return torch.cat(parts, dim=1)


@torch.no_grad()
def hidden_states(model, ids, dev="cuda"):
    """把一段 id 喂进去，返回每个位置的隐状态 [T, H]（CPU 张量）。"""
    was = model.training
    model.eval()
    e = model.emb(torch.tensor([ids], device=dev))
    o = model._chunked(e) if model.reset_every else model.rnn(e)[0]
    model.train(was)
    return o[0].float().cpu()


@torch.no_grad()
def generate(model, v, dev="cuda", prompt="", max_new=64, temperature=0.0, seed=0, topk=5):
    """从 prompt（没有 prompt 就从 <eos>，即上一首诗的结尾）接着写。temperature=0 贪心；>0 按概率采样。

    返回（文本, id 列表, 录制用的每一步候选）。每一步只保留前 topk 个候选。
    reset_every=k 时也能带 prompt：prompt 按 k 个字一段处理，生成时接着段边界继续。
    """
    was = model.training
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    ids = v.encode(prompt) if prompt else [v.eos]
    e = model.emb(torch.tensor([ids], device=dev))
    k = model.reset_every
    pos = len(ids)                                  # 下一个要生成的字的位置
    if k:
        o = model._chunked(e)
        logits = model.out(o[:, -1])
        r = pos % k
        seg = e[:, -k:] if r == 0 else e[:, -r:]     # 最后一段，用来取 h_{pos-1}
        _, h = model.rnn(seg, None)
    else:
        o, h = model.rnn(e)
        logits = model.out(o[:, -1])

    out_ids, steps = [], []
    for _ in range(max_new):
        z = logits[0].float()
        if temperature > 0:
            z = z / temperature
        p = F.softmax(z, -1)
        top = p.topk(topk)
        nxt = int(torch.multinomial(p, 1, generator=g)) if temperature > 0 else int(p.argmax())
        cands = [[v.itos[int(i)], float(q)] for i, q in zip(top.indices, top.values)]
        steps.append({"cands": cands, "chosen": v.itos[nxt]})
        if nxt == v.eos:
            break
        out_ids.append(nxt)
        old_pos = pos
        pos += 1
        if k and old_pos % k == 0:                   # 刚写的这个字是一段的开头：读它时 h=0
            h = None
        o, h = model.rnn(model.emb(torch.tensor([[nxt]], device=dev)), h)
        logits = model.out(o[:, -1])
    model.train(was)
    return v.decode(out_ids), out_ids, steps

def load(path, dev="cuda"):
    """读回 3_1 存下的模型：返回（模型, 存档里的其他东西）。"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["vocab_size"] = cfg.pop("vocab")
    model = CharRNN(**cfg)
    model.load_state_dict(ck["model"])
    return model.to(dev), ck
