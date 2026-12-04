"""第 6 章的模型：双向 GRU 编码器 + GRU 解码器，三种“上下文”可选。

    attn="none"      每一步都用同一个向量：编码器读完整句后的状态（第 5 章的做法）
    attn="additive"  加性注意力（Bahdanau 2014）：score = vᵀ tanh(W_s s + W_h h_j)
    attn="dot"       点积注意力（Luong 2015）：score = s · h_j

上句和下句等长，所以解码器正好生成 len(上句) 个字，不需要结束符；一个批次里的句子长度相同，不需要补齐。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.poems import vocab
from common.train import batches


# ANCHOR: additive
class AdditiveAttention(nn.Module):
    def __init__(self, dec_dim, enc_dim, att_dim=256):
        super().__init__()
        self.W_s = nn.Linear(dec_dim, att_dim, bias=False)
        self.W_h = nn.Linear(enc_dim, att_dim, bias=False)
        self.v = nn.Linear(att_dim, 1, bias=False)

    def forward(self, s, H):                     # s: [B, dec_dim]  H: [B, S, enc_dim]
        e = self.v(torch.tanh(self.W_s(s)[:, None, :] + self.W_h(H))).squeeze(-1)   # [B, S]
        a = F.softmax(e, dim=-1)                  # 每一行加起来是 1
        return torch.bmm(a[:, None, :], H).squeeze(1), a      # 上下文 [B, enc_dim]，权重 [B, S]
# ANCHOR_END: additive


# ANCHOR: dot
class DotAttention(nn.Module):
    def forward(self, s, H):                     # 要求 dec_dim == enc_dim
        e = torch.bmm(H, s[:, :, None]).squeeze(-1)           # [B, S]：s 和每个 h_j 的点积
        a = F.softmax(e, dim=-1)
        return torch.bmm(a[:, None, :], H).squeeze(1), a
# ANCHOR_END: dot


class Seq2Seq(nn.Module):
    def __init__(self, V, attn="additive", emb=256, hid=256):
        super().__init__()
        self.attn_kind = attn
        self.emb = nn.Embedding(V, emb)                      # 上句、下句共用一张字表
        self.enc = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        enc_dim = dec_dim = 2 * hid
        self.init = nn.Linear(enc_dim, dec_dim)
        self.dec = nn.GRUCell(emb + enc_dim, dec_dim)
        self.attn = {"additive": AdditiveAttention(dec_dim, enc_dim), "dot": DotAttention(), "none": None}[attn]
        self.out = nn.Linear(dec_dim + enc_dim, V)

    def encode(self, src):                                   # src: [B, S]
        H, last = self.enc(self.emb(src))                    # H: [B, S, 2*hid]
        summary = torch.cat([last[0], last[1]], dim=-1)      # 正向读到句尾 + 反向读到句首
        return H, summary

    # ANCHOR: step
    def step(self, y_prev, s, H, summary):
        """解码一步：先决定“看上句哪里”，再更新状态、给出下一个字的分数。"""
        if self.attn is None:
            ctx, a = summary, None                           # 每一步都是同一个向量
        else:
            ctx, a = self.attn(s, H)                         # 用上一步的状态去查上句
        s = self.dec(torch.cat([self.emb(y_prev), ctx], dim=-1), s)
        logits = self.out(torch.cat([s, ctx], dim=-1))
        return logits, s, a
    # ANCHOR_END: step

    def forward(self, src, tgt, bos):
        """老师强制：第 t 步的输入是真实下句的第 t-1 个字。返回 logits [B, T, V] 和注意力 [B, T, S]。"""
        H, summary = self.encode(src)
        s = torch.tanh(self.init(summary))
        y = torch.full_like(tgt[:, 0], bos)
        logits, attns = [], []
        for t in range(tgt.shape[1]):
            lg, s, a = self.step(y, s, H, summary)
            logits.append(lg)
            attns.append(a)
            y = tgt[:, t]
        att = torch.stack(attns, 1) if attns[0] is not None else None
        return torch.stack(logits, 1), att

    @torch.no_grad()
    def generate(self, src, bos, topk=5):
        """贪心生成；同时返回每一步的前 topk 个候选和注意力，供录制。src: [1, S]。"""
        H, summary = self.encode(src)
        s = torch.tanh(self.init(summary))
        y = torch.full_like(src[:, 0], bos)
        out, steps = [], []
        for _ in range(src.shape[1]):
            lg, s, a = self.step(y, s, H, summary)
            p = F.softmax(lg[0], -1)
            top = p.topk(topk)
            y = lg.argmax(-1)
            out.append(int(y))
            steps.append({"cands": list(zip(top.indices.tolist(), top.values.tolist())),
                          "attn": None if a is None else a[0].tolist()})
        return out, steps


def encode_pairs(pairs, v):
    return [(v.encode(p["src"]), v.encode(p["tgt"])) for p in pairs]


def length_batches(data, batch_size, seed):
    """按上句长度分组后再切批，批内长度一致；各组的批次交错打乱。"""
    groups = {}
    for x in data:
        groups.setdefault(len(x[0]), []).append(x)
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
    """返回（平均交叉熵，逐位置的准确率字典 {位置: 准确率}），按 5 字、7 字分别统计准确率。"""
    model.eval()
    total, n = 0.0, 0
    hit = {}
    for batch in length_batches(data, batch_size, seed=0):
        src, tgt = to_tensors(batch, dev)
        logits, _ = model(src, tgt, bos)
        total += F.cross_entropy(logits.flatten(0, 1), tgt.flatten(), reduction="sum").item()
        n += tgt.numel()
        right = (logits.argmax(-1) == tgt).float().sum(0).tolist()
        L = tgt.shape[1]
        for i, r in enumerate(right):
            h = hit.setdefault((L, i), [0.0, 0])
            h[0] += r
            h[1] += tgt.shape[0]
    model.train()
    return total / n, {k: h[0] / h[1] for k, h in sorted(hit.items())}


def train(attn, train_data, val_data, steps, dev, log_every=200, seed=0, lr=2e-3, batch_size=256):
    """训练一个模型；train_data/val_data 是 [(上句 id 列表, 下句 id 列表)]。返回（模型，验证集损失曲线 [(步数, 损失)]）。"""
    from common.train import seed_all
    seed_all(seed)
    v = vocab()
    model = Seq2Seq(len(v), attn).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    curve, step, epoch = [], 0, 0
    while step < steps:
        for batch in length_batches(train_data, batch_size, seed=seed * 100 + epoch):
            if step % log_every == 0:
                curve.append((step, evaluate(model, val_data, dev, v.bos)[0]))
            src, tgt = to_tensors(batch, dev)
            logits, _ = model(src, tgt, v.bos)
            loss = F.cross_entropy(logits.flatten(0, 1), tgt.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step >= steps:
                break
        epoch += 1
    curve.append((step, evaluate(model, val_data, dev, v.bos)[0]))
    return model, curve


def recite_pairs(split, lengths, per_length, seed=0):
    """“倒背”任务：从诗里截一段 L 个字（含标点），目标是把它倒过来。每个长度取 per_length 段。"""
    import random
    from common.poems import load_poems
    v = vocab()
    rng = random.Random(seed)
    texts = [p["text"] for p in load_poems(split)]
    out = []
    for L in lengths:
        pool = [t for t in texts if len(t) >= L]
        for _ in range(per_length):
            t = rng.choice(pool)
            i = rng.randrange(len(t) - L + 1)
            seg = t[i:i + L]
            out.append((v.encode(seg), v.encode(seg[::-1])))
    return out
