"""第 33 章共用模块：logit lens、induction head 评分、注意力头置零和线性探针。"""
from contextlib import contextmanager
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.train import seed_all


def clean_piece(s):
    """把 token 文字里的换行和纯空格换成可见符号，方便画在热力图坐标轴上。"""
    s = s.replace("\n", "↵").replace("\t", "⇥")
    if s and not s.strip():
        return "␣" * min(len(s), 3)
    return s.strip() if len(s) > 1 and s.startswith(" ") else s


# ANCHOR: logit_lens
@torch.no_grad()
def logit_lens(model, ids):
    """把每层隐状态经 final norm 和 lm_head 投影回词表，追踪最终 top-1 的概率与排名。"""
    out = model(ids, output_hidden_states=True)
    hiddens, final_logits = out.hidden_states, out.logits[0].float()
    target = final_logits.argmax(-1)                             # [T]：最终 top-1 token
    n_layers = len(hiddens) - 1
    probs, ranks, top1_ids, top1_probs = [], [], [], []
    for l, h in enumerate(hiddens):
        # 最后一层已过 final norm，中间层要手动补
        lg = model.lm_head(h if l == n_layers else model.model.norm(h))[0].float()
        p = lg.softmax(-1)
        probs.append(p.gather(-1, target[:, None])[:, 0])        # 最终 top-1 的概率
        ranks.append((lg > lg.gather(-1, target[:, None])).sum(-1) + 1)
        top_p, top_i = p.max(-1)
        top1_ids.append(top_i)
        top1_probs.append(top_p)
    max_diff = float((model.lm_head(hiddens[-1])[0].float() - final_logits).abs().max())
    return (torch.stack(probs), torch.stack(ranks), torch.stack(top1_ids),
            torch.stack(top1_probs), target, max_diff)
# ANCHOR_END: logit_lens


def make_repeated_seqs(pool, n, L=8, R=4, seed=42):
    """构造 n 条长度 L 的互异随机序列，每条重复 R 次；同时造一份打乱后几份的对照序列。"""
    rng = random.Random(seed)
    rep, shuf = [], []
    for _ in range(n):
        block = rng.sample(pool, L)
        rep.append(block * R)
        s = list(block)
        for _ in range(R - 1):
            b = list(block)
            while any(b[j] == block[j] for j in range(L)):
                rng.shuffle(b)
            s.extend(b)
        shuf.append(s)
    return torch.tensor(rep, dtype=torch.long), torch.tensor(shuf, dtype=torch.long)


def uniform_induction_baseline(L=8, R=4):
    """均匀注意力在第二份以后命中的所有 induction 目标位置上的平均权重之和。"""
    T = L * R
    vals = []
    for t in range(L, T):
        targets = [t - k * L + 1 for k in range(1, R) if 1 <= t - k * L + 1 < t]
        vals.append(len(targets) / (t + 1))
    return sum(vals) / len(vals)


# ANCHOR: induction_score
def induction_scores(atts, L=8, R=4):
    """计算每个头在重复序列上的 induction score（看前一次相同 token 后面那一格的权重之和）。"""
    T = L * R
    scores = []
    for att in atts:                                             # att: [B, H, T, T]
        per_pos = []
        for t in range(L, T):
            targets = [t - k * L + 1 for k in range(1, R) if 1 <= t - k * L + 1 < t]
            per_pos.append(att[:, :, t, targets].float().sum(-1))
        scores.append(torch.stack(per_pos, dim=-1).mean(dim=(0, 2)))
    return torch.stack(scores)                                   # [n_layer, n_head]
# ANCHOR_END: induction_score


def prev_token_scores(atts):
    """计算每个头看紧邻前一格（t → t-1）的平均注意力权重，返回 [n_layer, n_head]。"""
    T = atts[0].shape[-1]
    idx = torch.arange(1, T, device=atts[0].device)
    return torch.stack([a[:, :, idx, idx - 1].float().mean(dim=(0, 2)) for a in atts])


# ANCHOR: ablate_heads
@contextmanager
def ablate_heads(o_projs, heads, head_dim):
    """在输出投影 o_proj 前把指定 (层, 头) 的切片置零，退出上下文后自动恢复。"""
    by_layer = {}
    for layer_idx, head_idx in heads:
        by_layer.setdefault(layer_idx, []).append(head_idx)
    def zero(hs):
        def pre_hook(_mod, inp):
            y = inp[0].clone()                                   # [B, T, H * hd]
            for h in hs:
                y[..., h * head_dim:(h + 1) * head_dim] = 0.0
            return (y,)
        return pre_hook
    hooks = [o_projs[i].register_forward_pre_hook(zero(hs)) for i, hs in by_layer.items()]
    try:
        yield
    finally:
        for hk in hooks:
            hk.remove()
# ANCHOR_END: ablate_heads


def macro_f1(pred, y, n_cls):
    """计算多分类 macro-F1。"""
    f1s = []
    for c in range(n_cls):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return sum(f1s) / len(f1s)


# ANCHOR: linear_probe
def fit_linear_probe(X_tr, y_tr, X_te, y_te, n_cls, steps=300, lr=1e-2, wd=1e-2, seed=0):
    """在冻结隐状态上训练一个单层线性分类器，返回测试集 (准确率, macro-F1, 预测)。"""
    seed_all(seed)
    mu = X_tr.mean(0, keepdim=True)                              # 只用训练集统计量标准化
    sd = X_tr.std(0, keepdim=True).clamp(min=1e-5)
    Xn_tr, Xn_te = (X_tr - mu) / sd, (X_te - mu) / sd
    clf = nn.Linear(X_tr.shape[1], n_cls).to(X_tr.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        loss = F.cross_entropy(clf(Xn_tr), y_tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = clf(Xn_te).argmax(-1)
    acc = float((pred == y_te).float().mean())
    return acc, macro_f1(pred, y_te, n_cls), pred
# ANCHOR_END: linear_probe
