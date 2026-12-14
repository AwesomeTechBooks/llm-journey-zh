# timeout: 300
"""全量训练和 1% 训练各建一份 1-gram 到 6-gram 表：验证集困惑度、没见过的比例，以及 1% 表写的诗。"""
import collections
import math
import random

from common.fmt import table
from common.poems import char_ngram_counts, load_poems, sample, vocab
from common.rec import Rec

ALPHA = 0.1
NMAX = 6
train = load_poems("train")
val = load_poems("val")
v = vocab()
alphabet = set()
for p in train + val:
    alphabet.update(p["text"])
V = len(alphabet) + 1                # 目标字符，加诗尾 $（^ 从不作目标）
frac = int(0.01 * len(train))
sub = sample(train, frac, seed=1)


def counts_for(poems, n):
    """任意一组诗上的 n-gram 计数（和 common.poems.char_ngram_counts 同样的补位规则）。"""
    c = collections.Counter()
    for p in poems:
        s = "^" * (n - 1) + p["text"] + "$"
        c.update(s[i:i + n] for i in range(len(s) - n + 1))
    return c


def evaluate(counter, n):
    """验证集上的加 α 平滑困惑度、没见过的比例；按字（n-gram）平均。"""
    # ANCHOR: ppl
    ctx_total = {}
    for gram, k in counter.items():
        ctx_total[gram[:-1]] = ctx_total.get(gram[:-1], 0) + k
    vc = char_ngram_counts("val", n)
    total = sum(vc.values())
    nll, unseen = 0.0, 0
    for gram, cnt in vc.items():
        seen = counter.get(gram, 0)
        if not seen:
            unseen += cnt
        p = (seen + ALPHA) / (ctx_total.get(gram[:-1], 0) + ALPHA * V)
        nll -= cnt * math.log(p)
    return math.exp(nll / total), unseen / total, len(counter)
    # ANCHOR_END: ppl


def make_index(counter):
    idx = {}
    for gram, k in counter.items():
        ctx = gram[:-1]
        d = idx.get(ctx)
        if d is None:
            idx[ctx] = {gram[-1]: k}
        else:
            d[gram[-1]] = d.get(gram[-1], 0) + k
    return idx


def sample_poem(n, seed, uni, bi, idx_n, max_len=48, min_len=8):
    rng = random.Random(seed)
    ctx = "^" * (n - 1)
    out = []
    while len(out) < max_len:
        d = None
        for k in (n, 2, 1):
            if k > n:
                continue
            if k == n:
                table_k = uni if n == 1 else bi if n == 2 else idx_n
            elif k == 2:
                table_k = bi
            else:
                table_k = uni
            key = ctx[-(k - 1):] if k > 1 else ""
            if key in table_k:
                d = table_k[key]
                break
        words = list(d)
        ch = rng.choices(words, weights=[d[w] for w in words])[0]
        if ch == "$" and len(out) >= min_len:
            break
        if ch in "^$":
            continue
        out.append(ch)
        ctx += ch
    return "".join(out)


def longest_common(s, text):
    for L in range(len(s), 0, -1):
        for i in range(len(s) - L + 1):
            sub = s[i:i + L]
            if sub in text:
                return L, sub
    return 0, ""


def sentences(s):
    out, cur = [], ""
    for ch in s:
        if ch in "，。？！；：":
            if len(cur) >= 5:
                out.append(cur)
            cur = ""
        else:
            cur += ch
    if len(cur) >= 5:
        out.append(cur)
    return out


val_chars = sum(len(p["text"]) for p in val)
print(f"训练集 {len(train):,} 首、{sum(len(p['text']) for p in train) / 1e4:.0f} 万字；"
      f"验证集 {len(val):,} 首、{val_chars / 1e4:.1f} 万字")
print(f"1% 训练集 {len(sub):,} 首；字表 {len(v):,} 个（含 4 个特殊符号）")
print(f"计数表按原始字符，目标字符 {len(alphabet):,} 个，加诗尾共 {V:,} 个候选；α = {ALPHA}")

rows = []
full_ppl, sub_ppl, full_unseen, sub_unseen = [], [], [], []
for n in range(1, NMAX + 1):
    cf = char_ngram_counts("train", n)
    pf, uf, sf = evaluate(cf, n)
    cs = counts_for(sub, n)
    ps, us, ss = evaluate(cs, n)
    rows.append([n, f"{sf:,}", f"{uf:.2%}", f"{pf:.1f}", f"{ss:,}", f"{us:.2%}", f"{ps:.1f}"])
    full_ppl.append(pf)
    sub_ppl.append(ps)
    full_unseen.append(uf)
    sub_unseen.append(us)
    if n == 5:
        c5_sub = cs
        size5 = len(cf)
        one5 = sum(1 for k in cf.values() if k == 1) / len(cf)

print("\n验证集上，全量训练和 1% 训练各建一份表")
print(table(["n", "全量表", "未见过", "困惑度", "1% 表", "未见过", "困惑度"], rows))
print(f"全量 5-gram 表：{size5:,} 条记录，其中 {one5:.2%} 只出现一次")

sub_text = "\n".join(p["text"] for p in sub)
uni = make_index(counts_for(sub, 1))
bi = make_index(counts_for(sub, 2))
idx5 = make_index(c5_sub)
print("\n1% 表的 5-gram 采样（种子 0、1，长度上限 48 个字）")
for seed in (0, 1):
    s = sample_poem(5, seed, uni, bi, idx5)
    L, sub_s = longest_common(s, sub_text)
    ss = sentences(s)
    hit = sum(1 for x in ss if x in sub_text)
    print(f"  {seed}: {s}")
    print(f"     长度 {len(s)}，最长公共子串 {L} 个字（{sub_s}），整句命中 {hit}/{len(ss)}")

rec = Rec(__file__)
ns = list(range(1, NMAX + 1))
rec.curve("ppl", "验证集困惑度随 n 变化",
          [{"name": "全量训练", "x": ns, "y": full_ppl},
           {"name": "1% 训练", "x": ns, "y": sub_ppl}],
          x={"label": "n（看前 n−1 个字）"}, y={"label": "困惑度（对数）", "log": True},
          note="验证集 1,383 首；加 α 平滑，α=0.1；纵轴对数")
rec.bar("unseen", "验证集里没见过的 n-gram 比例", [str(n) for n in ns[1:]],
        [{"name": "全量训练", "values": full_unseen[1:]},
         {"name": "1% 训练", "values": sub_unseen[1:]}],
        y={"label": "没见过的比例", "percent": True, "min": 0, "max": 1},
        note="按验证集的 n-gram 出现次数加权；n-gram 含诗首、诗尾标记；全量 n=1 只有 0.04%（1% 为 3.37%），图中从 n=2 开始")
rec.table("ppl_table", "验证集困惑度",
          ["n", "全量训练", "1% 训练"],
          [[n, f"{full_ppl[n - 1]:.1f}", f"{sub_ppl[n - 1]:.1f}"] for n in ns],
          align=["r", "r", "r"], note="加 α 平滑，α=0.1；候选空间 7,535")
rec.save()
