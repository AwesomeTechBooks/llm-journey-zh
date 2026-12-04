"""第 5 章的模型：GRU 编码器 + GRU 解码器，没有注意力。

默认双向编码器：正向和反向读到最后的状态拼成 512 维，当作上句的摘要。
bidirectional=False 时单向编码器只交出 256 维，再投影到 512 维，
解码器的输入接口因此和双向版完全一样，可以直接比较。

参数名和形状与 ch06/seq2seq.py 的 Seq2Seq(attn="none") 一致，
第 6 章可以 load_state_dict 直接接着用。
"""
import collections
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.poems import vocab
from common.train import batches, fit


class Seq2Seq(nn.Module):
    def __init__(self, V, emb=256, hid=256, bidirectional=True):
        super().__init__()
        self.bidirectional = bidirectional
        self.emb = nn.Embedding(V, emb)                      # 上句、下句共用一张字表
        self.enc = nn.GRU(emb, hid, batch_first=True, bidirectional=bidirectional)
        self.init = nn.Linear(2 * hid, 2 * hid)
        self.dec = nn.GRUCell(emb + 2 * hid, 2 * hid)
        self.out = nn.Linear(2 * (2 * hid), V)
        # 只有单向编码器需要它：把 256 维的最后状态投到 512 维
        self.proj = None if bidirectional else nn.Linear(hid, 2 * hid)

    # ANCHOR: encode
    def encode(self, src):                                   # src: [B, S]
        H, last = self.enc(self.emb(src))                    # H: [B, S, 2*hid]
        if self.bidirectional:
            summary = torch.cat([last[0], last[1]], dim=-1)  # 正向读到句尾 + 反向读到句首
        else:
            summary = self.proj(last[0])                     # 单向：256 维投到 512 维
        return H, summary
    # ANCHOR_END: encode

    # ANCHOR: step
    def step(self, y_prev, s, summary):
        """解码一步：上一个字和整句摘要一起进 GRU，再给出下一个字的分数。"""
        ctx = summary                                        # 每一步都是同一个向量
        s = self.dec(torch.cat([self.emb(y_prev), ctx], dim=-1), s)
        logits = self.out(torch.cat([s, ctx], dim=-1))       # [B, V]
        return logits, s
    # ANCHOR_END: step

    def forward(self, src, tgt, bos):
        """老师强制：第 t 步的输入是真实下句的第 t-1 个字。返回 logits [B, T, V]。"""
        _, summary = self.encode(src)
        s = torch.tanh(self.init(summary))
        y = torch.full_like(tgt[:, 0], bos)
        logits = []
        for t in range(tgt.shape[1]):
            lg, s = self.step(y, s, summary)
            logits.append(lg)
            y = tgt[:, t]
        return torch.stack(logits, 1)

    @torch.no_grad()
    def generate(self, src, bos, topk=6):
        """自由生成：每一步都拿自己上一步的输出当前缀。返回 id 和每步候选。"""
        _, summary = self.encode(src)
        s = torch.tanh(self.init(summary))
        y = torch.full_like(src[:, 0], bos)
        out, steps = [], []
        for _ in range(src.shape[1]):
            lg, s = self.step(y, s, summary)
            p = F.softmax(lg[0], -1)
            top = p.topk(topk)
            y = lg.argmax(-1)
            out.append(int(y))
            steps.append({"cands": [(int(i), float(v)) for v, i in zip(top.values, top.indices)],
                          "chosen": int(y)})
        return out, steps


def encode_pairs(pairs, v):
    return [(v.encode(p["src"]), v.encode(p["tgt"])) for p in pairs]


@torch.no_grad()
def generate(model, src, bos, topk=6):
    return model.generate(src, bos, topk)


def length_batches(data, batch_size, seed):
    """按上句长度分组后再切批，批内长度一致；各组的批次交错打乱。"""
    groups = collections.defaultdict(list)
    for x in data:
        groups[len(x[0])].append(x)
    all_batches = []
    for k, items in sorted(groups.items()):
        all_batches += list(batches(items, batch_size, shuffle=True, seed=seed + k))
    order = list(batches(list(range(len(all_batches))), 1, shuffle=True, seed=seed))
    return [all_batches[i[0]] for i in order]


def to_tensors(batch, dev):
    src = torch.tensor([b[0] for b in batch], device=dev)
    tgt = torch.tensor([b[1] for b in batch], device=dev)
    return src, tgt


@torch.no_grad()
def evaluate(model, data, dev, bos, batch_size=512):
    """老师强制下的平均交叉熵和逐位置准确率，键是（下句长度，位置）。"""
    was = model.training
    model.eval()
    total, n = 0.0, 0
    hit = {}
    for batch in length_batches(data, batch_size, seed=0):
        src, tgt = to_tensors(batch, dev)
        logits = model(src, tgt, bos)
        total += F.cross_entropy(logits.flatten(0, 1), tgt.flatten(), reduction="sum").item()
        n += tgt.numel()
        right = (logits.argmax(-1) == tgt).float().sum(0).tolist()
        L = tgt.shape[1]
        for i, r in enumerate(right):
            h = hit.setdefault((L, i), [0.0, 0])
            h[0] += r
            h[1] += tgt.shape[0]
    model.train(was)
    return total / n, {k: h[0] / h[1] for k, h in sorted(hit.items())}


@torch.no_grad()
def free_generate(model, src, bos):
    """不带老师强制的整批生成，返回 [B, T]。"""
    _, summary = model.encode(src)
    s = torch.tanh(model.init(summary))
    y = torch.full_like(src[:, 0], bos)
    out = []
    for _ in range(src.shape[1]):
        lg, s = model.step(y, s, summary)
        y = lg.argmax(-1)
        out.append(y)
    return torch.stack(out, 1)


@torch.no_grad()
def accuracy(model, data, dev, bos, free=False, batch_size=512):
    """总逐字准确率和按绝对位置统计的准确率；free=True 时喂模型自己的输出。"""
    was = model.training
    model.eval()
    hit, cnt = collections.defaultdict(float), collections.defaultdict(int)
    for batch in length_batches(data, batch_size, seed=0):
        src, tgt = to_tensors(batch, dev)
        pred = free_generate(model, src, bos) if free else model(src, tgt, bos).argmax(-1)
        right = (pred == tgt).float().sum(0).tolist()
        for i, r in enumerate(right):
            hit[i] += r
            cnt[i] += tgt.shape[0]
    model.train(was)
    total = sum(hit.values()) / sum(cnt.values())
    return total, {i: hit[i] / cnt[i] for i in sorted(cnt)}


def shuffle_sources(data, seed=0):
    """保持下句不变，把上句在同一长度的组内打乱。"""
    groups = collections.defaultdict(list)
    for src, tgt in data:
        groups[len(src)].append((src, tgt))
    rng = random.Random(seed)
    out = []
    for _, items in sorted(groups.items()):
        srcs = [s for s, _ in items]
        rng.shuffle(srcs)
        out += [(s, t) for s, (_, t) in zip(srcs, items)]
    return out


def train_model(model, train_data, val_data, steps, dev, batch_size=256,
                lr=2e-3, eval_every=200, seed=0):
    """用 common.train.fit 训练，按验证损失留下最好的一次参数。"""
    v = vocab()
    first = length_batches(train_data, batch_size, seed=seed * 100)
    n_batches = len(first)
    epochs = {0: first}

    def next_batch(step):
        ep = step // n_batches
        if ep not in epochs:
            epochs[ep] = length_batches(train_data, batch_size, seed=seed * 100 + ep)
        return epochs[ep][step % n_batches]

    best = {"val": float("inf"), "step": -1, "state": None}
    evals = {"n": 0}

    def eval_fn(m):
        val = evaluate(m, val_data, dev, v.bos)[0]
        at = evals["n"] * eval_every
        evals["n"] += 1
        if val < best["val"]:
            best.update(val=val, step=at,
                        state={k: t.detach().to("cpu", copy=True) for k, t in m.state_dict().items()})
        return val

    def loss_fn(m, batch):
        src, tgt = to_tensors(batch, dev)
        logits = m(src, tgt, v.bos)
        return F.cross_entropy(logits.flatten(0, 1), tgt.flatten())

    hist = fit(model, loss_fn, next_batch, steps, lr=lr, clip=1.0,
               eval_fn=eval_fn, eval_every=eval_every, amp=False, device=dev)
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    hist["best"] = best
    return hist


def steps_as_text(steps, v):
    """把 generate 录下的 id 候选换成字，交给 Rec.gen。"""
    out = []
    for st in steps:
        out.append({"cands": [[v.itos[i], p] for i, p in st["cands"]],
                    "chosen": v.itos[st["chosen"]]})
    return out


@torch.no_grad()
def beam_search(model, src, bos, width=5, length=None):
    """固定长度的束搜索：每一步保留累计对数概率最高的 width 个前缀。
    返回（最好的 id 列表，整句对数概率）。src 是 [1, S]。"""
    _, summary = model.encode(src)
    B = width
    s = torch.tanh(model.init(summary)).repeat(B, 1)
    summary = summary.repeat(B, 1)
    scores = torch.full((B,), -1e9, device=src.device)
    scores[0] = 0.0
    ys = torch.full((B,), bos, dtype=torch.long, device=src.device)
    prefixes = [[] for _ in range(B)]
    for _ in range(length):
        logits, s_new = model.step(ys, s, summary)           # [B, V]
        logp = F.log_softmax(logits, -1) + scores[:, None]
        topv, topi = logp.flatten().topk(B)
        parent = torch.div(topi, logits.shape[-1], rounding_mode="floor")
        tok = topi % logits.shape[-1]
        s = s_new[parent]
        ys = tok
        scores = topv
        prefixes = [prefixes[int(p)] + [int(k)] for p, k in zip(parent.tolist(), tok.tolist())]
    i = int(scores.argmax())
    return prefixes[i], float(scores[i])


@torch.no_grad()
def steps_for_prefix(model, src, prefix, bos, v, topk=6):
    """按给定前缀做老师强制，录下每一步的候选分布（给 gen 视图用）。"""
    _, summary = model.encode(src)
    s = torch.tanh(model.init(summary))
    y = torch.full_like(src[:, 0], bos)
    steps = []
    for tok in prefix:
        lg, s = model.step(y, s, summary)
        p = F.softmax(lg[0], -1)
        top = p.topk(topk)
        steps.append({"cands": [[v.itos[int(i)], float(val)] for val, i in zip(top.values, top.indices)],
                      "chosen": v.itos[int(tok)]})
        y = torch.full_like(src[:, 0], int(tok))
    return steps
