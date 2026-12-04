"""第 4 章的延迟回忆任务：序列开头放一个目标字，隔 L−1 个字后跟 <eos>，
模型要在 <eos> 位置把开头那个字写出来。

四种循环模型共用同一套数据和训练循环：
    rnn              nn.RNN
    lstm             nn.LSTM
    gru              nn.GRU
    lstm_forget0     手写的 LSTM，遗忘门固定为 0（4.6 节的“弄坏它”）
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.poems import load_poems, vocab
from common.train import fit, seed_all

# 训练和测试用同样的八档长度（5、15、…、65、80）
LENGTHS = [5, 15, 25, 35, 45, 55, 65, 80]


class RecallTask:
    """按需生成延迟回忆的批次。

    目标字从字表里均匀抽（不含 4 个特殊符号）；中间的内容从诗句里随机截一段，
    所以目标字和后面的内容没有搭配关系，模型只能靠“记住开头那一个字”。
    """

    def __init__(self, split, lengths=LENGTHS, seed=0, n_targets=128):
        v = vocab()
        texts = [p["text"] for p in load_poems(split)]
        self.stream = torch.tensor([v.stoi[c] for t in texts for c in t if c in v.stoi], dtype=torch.long)
        # 目标字取最常见的 n_targets 个：要考的是“记住多久”，不是从 6,000 个字里认字
        self.targets = torch.arange(4, 4 + n_targets, dtype=torch.long)
        self.lengths = list(lengths)
        self.eos = v.eos
        self.g = torch.Generator().manual_seed(seed)

    def batch(self, batch_size=128, length=None):
        if length is None:
            k = int(torch.randint(len(self.lengths), (1,), generator=self.g))
            length = self.lengths[k]
        n = length - 1
        start = torch.randint(0, len(self.stream) - n + 1, (batch_size,), generator=self.g)
        idx = start[:, None] + torch.arange(n)[None, :]
        content = self.stream[idx]                                # [B, L-1]
        tgt = self.targets[torch.randint(0, len(self.targets), (batch_size,), generator=self.g)]
        eos = torch.full((batch_size, 1), self.eos, dtype=torch.long)
        x = torch.cat([tgt[:, None], content, eos], dim=1)        # [B, L+1]
        return x, tgt

    def fixed(self, length, n=200, seed=0):
        """固定种子生成测试批次；三个模型用同一批，比较才公平。"""
        g = self.g
        state = g.get_state()
        self.g = torch.Generator().manual_seed(seed + length)
        x, y = self.batch(n, length)
        self.g = torch.Generator()
        self.g.set_state(state)
        return x, y


class RecallModel(nn.Module):
    def __init__(self, kind, V, emb=64, hid=64):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(V, emb)
        cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = cls(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, V)

    def forward(self, x):
        e = self.emb(x)
        h, _ = self.rnn(e)                                        # [B, T, H]
        return self.out(h[:, -1]), h                              # 只取 <eos> 那一步


class ZeroForgetLSTM(nn.Module):
    """手写 LSTM，把遗忘门固定成 0：c_t = i_t * g_t，c_{t-1} 一点也传不过来。"""

    def __init__(self, V, emb=64, hid=64):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        self.cell = nn.LSTMCell(emb, hid)
        self.out = nn.Linear(hid, V)
        self.hid = hid

    def forward(self, x):
        B, T = x.shape
        e = self.emb(x)
        h = torch.zeros(B, self.hid, device=x.device)
        c = torch.zeros(B, self.hid, device=x.device)
        for t in range(T):
            gates = F.linear(e[:, t], self.cell.weight_ih, self.cell.bias_ih) + \
                    F.linear(h, self.cell.weight_hh, self.cell.bias_hh)
            i, f, g, o = gates.chunk(4, dim=-1)
            i, g, o = torch.sigmoid(i), torch.tanh(g), torch.sigmoid(o)
            c = i * g                                             # f 固定为 0
            h = o * torch.tanh(c)
        return self.out(h), h


def make_model(kind, V, emb=64, hid=64):
    if kind == "lstm_forget0":
        return ZeroForgetLSTM(V, emb, hid)
    return RecallModel(kind, V, emb, hid)


def loss_fn(model, batch):
    x, y = batch
    logits, _ = model(x)
    return F.cross_entropy(logits, y)


def train_recall(kind, steps=2000, seed=0, lr=2e-3, clip=1.0, batch_size=128, emb=64, hid=64, n_targets=128):
    """训练一个延迟回忆模型；返回（模型，训练记录）。数据顺序对每个模型都一样。"""
    seed_all(seed)
    v = vocab()
    model = make_model(kind, len(v), emb, hid)
    task = RecallTask("train", seed=seed, n_targets=n_targets)
    hist = fit(model, loss_fn, lambda step: task.batch(batch_size), steps,
               lr=lr, clip=clip, amp=False, eval_every=100)
    return model, hist


@torch.no_grad()
def accuracy(model, task, lengths=LENGTHS, n=200):
    """每个长度 200 段，返回 {长度: 准确率}。"""
    model.eval()
    out = {}
    for L in lengths:
        x, y = task.fixed(L, n=n)
        logits, _ = model(x)
        out[L] = (logits.argmax(-1) == y).float().mean().item()
    model.train()
    return out


def save_model(path, model, kind, emb=64, hid=64):
    torch.save({"kind": kind, "emb": emb, "hid": hid, "model": model.state_dict()}, path)


def load_model(path):
    d = torch.load(path, map_location="cpu")
    model = make_model(d["kind"], len(vocab()), d["emb"], d["hid"])
    model.load_state_dict(d["model"])
    return model, d
