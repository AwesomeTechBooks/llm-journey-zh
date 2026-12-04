"""第 2 章用的固定窗口字符 MLP，以及手算 softmax/交叉熵/梯度的对照函数。

窗口里的 8 个字各查一个 64 维向量，拼成 512 维，过一层 512 维隐层，输出 5,984 个分数。
"""
import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.train import fit, seed_all


class WindowMLP(nn.Module):
    """看最近 window 个字，猜下一个字。"""

    def __init__(self, vocab_size, window=8, dim=64, hidden=512):
        super().__init__()
        self.cfg = SimpleNamespace(ctx=window, vocab=vocab_size, dim=dim, hidden=hidden)
        self.embed = nn.Embedding(vocab_size, dim)
        self.fc1 = nn.Linear(window * dim, hidden)
        self.fc2 = nn.Linear(hidden, vocab_size)
        self.last_lm_loss = None

    # ANCHOR: forward
    def forward(self, x, y=None):
        e = self.embed(x)                              # [B, W, d]
        h = torch.tanh(self.fc1(e.flatten(1)))         # [B, hidden]
        logits = self.fc2(h)                           # [B, V]
        loss = None
        if y is not None:
            loss = F.cross_entropy(logits, y.flatten())    # 每个位置都算一个字
            self.last_lm_loss = loss.detach()
        return logits, loss, None
    # ANCHOR_END: forward


def sample_windows(tokens, batch_size, window, gen, device="cuda", span=8):
    """每段固定抽 span 个目标位置，每个位置用它前面 window 个字当输入。

    这样不管 window 是 2、4 还是 8，每步都训练同样的 512 个字位，验证也用同样的目标位置：
    比较的是「看多长的上下文」，不是「谁训练得多」。返回 (x [B*span, window], y [B*span])。
    在 CPU 上用 gen 抽起点、切好再搬到 device：同样的种子在 CPU 和 GPU 上抽到的窗口完全一样，
    trigram 和 MLP 才能比在同一批位置上。
    """
    starts = torch.randint(max(window, span) - 1, len(tokens) - span - 1, (batch_size,), generator=gen)
    xs, ys = [], []
    for j in starts.tolist():
        for p in range(j, j + span):
            xs.append(tokens[p - window + 1:p + 1])
            ys.append(tokens[p + 1])
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    return x, y


@torch.no_grad()
def eval_loss(model, tokens, window, device="cuda", n_batches=20, batch_size=64, seed=1234):
    """固定种子抽 20 批窗口，返回平均交叉熵（nat/字）。每次调用都是同一批窗口。"""
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(n_batches):
        x, y = sample_windows(tokens, batch_size, window, g, device)
        _, loss, _ = model(x, y)
        total += float(loss)
    model.train(was)
    return total / n_batches


class Trigram:
    """加 α 平滑的字符 trigram。计数压成一个排好序的 int64 数组：key = (a*V + b)*V + c。"""

    def __init__(self, tokens, vocab_size, alpha=0.1):
        self.V, self.alpha = vocab_size, alpha
        t = tokens.long()
        keys = (t[:-2] * vocab_size + t[1:-1]) * vocab_size + t[2:]
        self.keys, self.counts = torch.unique(keys, return_counts=True)

    def _span(self, a, b):
        base = (int(a) * self.V + int(b)) * self.V
        lo = int(torch.searchsorted(self.keys, base))
        hi = int(torch.searchsorted(self.keys, base + self.V))
        return base, self.keys[lo:hi] - base, self.counts[lo:hi]

    def logprob(self, a, b, c):
        """返回 (log p(c|a,b), 这个上下文在训练集里出现过没有)。"""
        base, ids, cnt = self._span(a, b)
        total = int(cnt.sum())
        denom = total + self.alpha * self.V
        p = self.alpha / denom
        hit = (ids == c).nonzero()
        if len(hit):
            p += float(cnt[hit[0, 0]]) / denom
        return math.log(p), total == 0

    def loss(self, x, y):
        """x [N, W] 每行的最后两个字是上下文；返回 (平均交叉熵, 没见过的上下文比例)。"""
        total, unseen = 0.0, 0
        for row in range(len(y)):
            lp, u = self.logprob(int(x[row, -2]), int(x[row, -1]), int(y[row]))
            total -= lp
            unseen += u
        return total / len(y), unseen / len(y)

    def sample(self, a, b, gen, smooth=True):
        """采样一个字。smooth=True 用加 α 的分布；False 只在见过的延续里按计数采样。"""
        base, ids, cnt = self._span(a, b)
        total = int(cnt.sum())
        denom = total + self.alpha * self.V
        if total == 0 or (smooth and torch.rand(1, generator=gen).item() < self.alpha * self.V / denom):
            return int(torch.randint(0, self.V, (1,), generator=gen))
        return int(ids[torch.multinomial(cnt.float(), 1, generator=gen)])


def trigram_loss(train_tokens, val_tokens, window, vocab_size, alpha=0.1,
                 n_batches=20, batch_size=64, seed=1234, tri=None):
    """同一批 20 个验证窗口上的 trigram 损失，和 eval_loss 用同样的种子、同样的位置。"""
    tri = tri or Trigram(train_tokens, vocab_size, alpha)
    g = torch.Generator().manual_seed(seed)
    total, unseen, n = 0.0, 0.0, 0
    for _ in range(n_batches):
        x, y = sample_windows(val_tokens, batch_size, window, g, "cpu")
        loss, u = tri.loss(x, y)
        total += loss * len(y)
        unseen += u * len(y)
        n += len(y)
    return total / n, unseen / n


def param_breakdown(model):
    """按嵌入、输入、输出三部分数参数，和 train.count_params 对得上。"""
    return {
        "嵌入层": model.embed.weight.numel(),
        "输入层": model.fc1.weight.numel() + model.fc1.bias.numel(),
        "输出层": model.fc2.weight.numel() + model.fc2.bias.numel(),
    }


def train_mlp(train_tokens, val_tokens, window, steps, vocab_size, *, batch_size=64, lr=1e-3,
              seed=0, device="cuda", eval_every=100, weight_decay=0.01, clip=1.0,
              schedule="cosine", warmup=100, on_step=None):
    """种一个窗口 MLP 并训练。返回 (model, hist)，hist 里有 train/val 曲线和秒数。"""
    seed_all(seed)
    model = WindowMLP(vocab_size, window).to(device)
    gen = torch.Generator().manual_seed(seed)
    next_batch = lambda step: sample_windows(train_tokens, batch_size, window, gen, device)
    loss_fn = lambda m, batch: m(batch[0], batch[1])[1]
    hist = fit(model, loss_fn, next_batch, steps, lr=lr, warmup=warmup, schedule=schedule,
               weight_decay=weight_decay, clip=clip, device=device, eval_every=eval_every,
               eval_fn=lambda m: eval_loss(m, val_tokens, window, device), on_step=on_step)
    return model, hist


def manual_softmax_grad(logits, y):
    """手算 softmax、交叉熵和对 logits 的梯度；返回 (loss, grad, 每行概率之和)。"""
    # ANCHOR: manual
    z = logits - logits.max(dim=1, keepdim=True).values
    e = torch.exp(z)
    p = e / e.sum(dim=1, keepdim=True)
    rows = torch.arange(len(y), device=y.device)
    loss = -(p[rows, y].log()).mean()
    grad = p.clone()
    grad[rows, y] -= 1
    grad /= len(y)
    # ANCHOR_END: manual
    return loss, grad, p.sum(dim=1)


def softmax_check(model, batch):
    """用双精度手算 softmax、交叉熵和对 logits 的梯度，再和 autograd 对一遍。

    返回 {"loss_manual", "loss_torch", "loss_diff", "grad_diff", "row_spread"}。
    """
    x, y = batch
    with torch.no_grad():
        logits = model(x)[0].double()
        loss_manual, grad, sums = manual_softmax_grad(logits, y)
        loss_torch = F.cross_entropy(logits, y)
    zz = logits.detach().clone().requires_grad_(True)
    F.cross_entropy(zz, y).backward()
    return {
        "loss_manual": float(loss_manual),
        "loss_torch": float(loss_torch),
        "loss_diff": abs(float(loss_manual - loss_torch)),
        "grad_diff": float((grad - zz.grad).abs().max()),
        "row_spread": float(sums.max() - sums.min()),
    }


@torch.no_grad()
def generate(model, prompt, n, v, device="cuda", seed=0, temperature=0.8):
    """从 prompt 后面接着采样 n 个字，遇到 <eos> 停。返回 id 列表。"""
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    ids = list(prompt)
    out = []
    for _ in range(n):
        ctx = ids[-model.cfg.ctx:]
        ctx = [v.eos] * (model.cfg.ctx - len(ctx)) + ctx
        logits, _, _ = model(torch.tensor([ctx], device=device))
        p = torch.softmax(logits[0].float() / temperature, dim=-1).cpu()
        nxt = int(torch.multinomial(p, 1, generator=g))
        if nxt == v.eos:
            break
        out.append(nxt)
        ids.append(nxt)
    model.train(was)
    return out
