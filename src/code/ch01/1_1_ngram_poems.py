# timeout: 300
"""统计 1-gram 到 5-gram（按字），按后缀回退采样写诗，并量它和训练集重合了多少。"""
import random

from common.fmt import table
from common.poems import char_ngram_counts, load_poems, vocab
from common.rec import Rec

NMAX = 5
SEEDS = (0, 1)
MAX_LEN = 48
MIN_LEN = 8


def is_han(ch):
    return "\u4e00" <= ch <= "\u9fff"


def make_index(counter):
    """把 {n-gram: 次数} 变成 {前 n−1 个字: {下一个字: 次数}}。"""
    idx = {}
    for gram, k in counter.items():
        ctx = gram[:-1]
        d = idx.get(ctx)
        if d is None:
            idx[ctx] = {gram[-1]: k}
        else:
            d[gram[-1]] = d.get(gram[-1], 0) + k
    return idx


def han_probs(d):
    """只保留汉字，重新归一化：比较的是“下一个汉字”，标点另算。"""
    total = sum(c for ch, c in d.items() if is_han(ch))
    if not total:
        return {}
    return {ch: c / total for ch, c in d.items() if is_han(ch)}


def top_han(d, k=5):
    p = han_probs(d)
    return sorted(p.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def sample_poem(n, seed, uni, bi, idx_n):
    """从 n-gram 表采样；上下文没见过就退回 2-gram、1-gram。"""
    rng = random.Random(seed)
    ctx = "^" * (n - 1)
    out, trace = [], []
    while len(out) < MAX_LEN:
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
                d, used = table_k[key], k
                break
        words = list(d)
        ch = rng.choices(words, weights=[d[w] for w in words])[0]
        if ch == "$" and len(out) >= MIN_LEN:
            break
        if ch in "^$":
            continue
        out.append(ch)
        ctx += ch
        trace.append({"ctx": key, "used": used, "dist": d, "chosen": ch})
    return "".join(out), trace


def longest_common(s, text):
    """s 和训练集的最长公共子串（长度、内容）。"""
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


poems = load_poems()
train = load_poems("train")
v = vocab()
train_chars = sum(len(p["text"]) for p in train)
all_chars = sum(len(p["text"]) for p in poems)
print(f"全唐诗 {all_chars / 1e4:.0f} 万字（{all_chars:,} 个字位），{len(poems):,} 首")
print(f"训练集 {train_chars / 1e4:.0f} 万字（{train_chars:,} 个字位），{len(train):,} 首；字表 {len(v):,} 个")

uni = make_index(char_ngram_counts("train", 1))
bi = make_index(char_ngram_counts("train", 2))

# 统计 5-gram、4-gram 时一次只留一份索引，省内存；3-gram 的索引后面录 bar 和 gen 还要用。
samples, traces, tops = {}, {}, {}
for n in (5, 4, 3, 2, 1):
    if n >= 3:
        idx_n = make_index(char_ngram_counts("train", n))
    elif n == 2:
        idx_n = bi
    else:
        idx_n = uni
    ctx = "床前明月"[-(n - 1):] if n > 1 else ""
    d = idx_n.get(ctx, {})
    tops[n] = (d, sum(d.values()))
    samples[n] = []
    for j, seed in enumerate(SEEDS):
        s, tr = sample_poem(n, seed, uni, bi, idx_n)
        samples[n].append(s)
        if n == 3 and j == 0:
            traces[3] = tr
    if n == 5:
        extra5 = idx_n.get("疑是地上", {})
    if n >= 4:
        del idx_n

print("\n“床前明月”之后的下一个字（训练集计数；概率只在汉字里归一化，标点另计）")
rows = []
for n in range(1, NMAX + 1):
    d, total = tops[n]
    ctx = "—" if n == 1 else "床前明月"[-(n - 1):]
    if total:
        cand = "  ".join(f"{ch} {p:.1%}" for ch, p in top_han(d, 5))
    else:
        cand = "（训练集里没有这个上下文）"
    rows.append([n, ctx, f"{total:,}", cand])
print(table(["n", "上下文", "接续次数", "概率最高的 5 个汉字"], rows))
total = sum(extra5.values()) if extra5 else 0
if total:
    cand = "  ".join(f"{ch} {p:.1%}" for ch, p in top_han(extra5, 3))
else:
    cand = "（训练集里没有这个上下文）"
print(f"“疑是地上”之后（5-gram，训练集 {total} 次）：{cand}")

# 整句、最长公共子串：量“像不像在抄训练集”，不靠肉眼说。
train_text = "\n".join(p["text"] for p in train)
print(f"\n训练集里“床前明月”出现 {train_text.count('床前明月')} 次；"
      f"“床前看月光”出现 {train_text.count('床前看月光')} 次")
print("\n用同一对种子 0 和 1，从各 n 采样（长度上限 48 个字，至少写 8 个字）")
lcs_rows = []
for n in range(1, NMAX + 1):
    print(f"\n{n}-gram")
    stats = []
    for j, s in enumerate(samples[n]):
        L, sub = longest_common(s, train_text)
        ss = sentences(s)
        hit = sum(1 for x in ss if x in train_text)
        stats.append((L, hit, len(ss)))
        print(f"  {SEEDS[j]}: {s}")
        print(f"     长度 {len(s)}，最长公共子串 {L} 个字（{sub}），整句命中 {hit}/{len(ss)}")
    lcs_rows.append([n, f"{stats[0][0]} / {stats[1][0]}",
                     f"{stats[0][1]}/{stats[0][2]} / {stats[1][1]}/{stats[1][2]}"])

space = len(v) ** 3
print(f"\n3-gram 的组合空间：{len(v):,}^3 = {space:.2e}")
print(f"全唐诗 {all_chars / 1e4:.0f} 万个字位，即使每个位置都不同，也只覆盖 {all_chars / space:.4%} 的 3-gram")

rec = Rec(__file__)
cats = []
for n in (3, 2, 1):
    for ch, _ in top_han(tops[n][0], 5):
        if ch not in cats:
            cats.append(ch)
series = []
for n in (1, 2, 3):
    p = han_probs(tops[n][0])
    series.append({"name": f"{n}-gram", "values": [p.get(ch, 0.0) for ch in cats]})
rec.bar("next_char", "“床前明月”之后的下一个汉字", cats, series,
        y={"label": "概率", "unit": "%", "percent": True, "min": 0},
        note="训练集计数；只列汉字，标点另计并重新归一化；n-gram 只看最后 n−1 个字")

prompt = list(samples[3][0][:2])
steps = []
for st in traces[3][2:14]:
    if st["chosen"] == "$":
        break
    d = st["dist"]
    total = sum(d.values())
    items = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    cands = [[ch, c / total] for ch, c in items]
    if st["chosen"] not in [c[0] for c in cands]:
        cands.append([st["chosen"], d[st["chosen"]] / total])
    step = {"cands": cands, "chosen": st["chosen"]}
    if st["used"] < 3:
        step["info"] = f"回退到 {st['used']}-gram"
    steps.append(step)
rec.gen("gen", "3-gram 表逐字写诗", prompt, steps,
        note="种子 0 的一次采样；回放 12 步，每步列前 8 个候选，选中的字不在其中时补上")
rec.table("lcs", "生成结果和训练集的重合",
          ["n", "最长公共子串（种子 0 / 1）", "整句命中（种子 0 / 1）"],
          lcs_rows, align=["r", "r", "r"],
          note="最长公共子串按生成文本和训练集逐字比；整句指不少于 5 字的分句")
rec.save()
