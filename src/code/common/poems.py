"""唐诗语料：读诗、字表、上句→下句配对。

语料由 common/prepare_data.py 生成（$LLMBOOK_DATA/poems.jsonl）。
"""
import collections
import json
import random
from functools import lru_cache

from .paths import DATA

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


@lru_cache(maxsize=1)
def _all_poems():
    with open(DATA / "poems.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_poems(split=None, forms=None):
    """split: 'train'/'val'/'test'/None（全部）；forms: 例如 {'五绝', '五律'}。"""
    return [p for p in _all_poems()
            if (split is None or p["split"] == split) and (forms is None or p["form"] in forms)]


class Vocab:
    """字表：0–3 是 <pad> <bos> <eos> <unk>，其余按训练集里的出现次数从多到少排。"""

    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad, self.bos, self.eos, self.unk = (self.stoi[s] for s in SPECIALS)

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi.get(c, self.unk) for c in text]

    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos:
                break
            if i in (self.pad, self.bos):
                continue
            out.append(self.itos[i])
        return "".join(out)


@lru_cache(maxsize=1)
def vocab(min_count=3):
    """训练集里出现不少于 min_count 次的字。第一次调用时生成 $LLMBOOK_DATA/vocab.json，之后直接读。"""
    path = DATA / f"vocab_min{min_count}.json"
    if path.exists():
        return Vocab(json.loads(path.read_text(encoding="utf-8")))
    counts = collections.Counter()
    for p in load_poems("train"):
        counts.update(p["text"])
    chars = sorted((c for c, n in counts.items() if n >= min_count), key=lambda c: (-counts[c], c))
    itos = SPECIALS + chars
    path.write_text(json.dumps(itos, ensure_ascii=False), encoding="utf-8")
    return Vocab(itos)


def couplets(split, lengths=(5, 7), forms=None):
    """上句→下句的配对：每一联（第 1、2 句，第 3、4 句……）是一对。

    返回字典列表：src、tgt（不带标点）、form、lian（第几联，从 0 数）、nlian（这首诗共几联）、title、author。
    只取两句等长、长度在 lengths 里的联。律诗的第 1、2 联（颔联、颈联）按格律要求对仗。
    """
    out = []
    for p in load_poems(split, forms):
        lines = p["lines"]
        n = len(lines) // 2
        for k in range(n):
            a, b = lines[2 * k], lines[2 * k + 1]
            if len(a) == len(b) and len(a) in lengths:
                out.append({"src": a, "tgt": b, "form": p["form"], "lian": k, "nlian": n,
                            "title": p["title"], "author": p["author"]})
    return out


def sample(items, n, seed=0):
    """固定种子抽样，保证每次运行取到同样的例子。"""
    rng = random.Random(seed)
    return rng.sample(items, min(n, len(items)))


def lm_text(split):
    """语言模型的语料：一首诗一行（只有正文，不带题目和作者）。"""
    return "\n".join(p["text"] for p in load_poems(split)) + "\n"


@lru_cache(maxsize=4)
def _lm_tokens(split, min_count):
    import torch
    v = vocab(min_count)
    ids = []
    for p in load_poems(split):
        ids += v.encode(p["text"])
        ids.append(v.eos)                  # 每首诗后面接 <eos>：模型学会“一首诗什么时候写完”
    return torch.tensor(ids, dtype=torch.long)


def lm_tokens(split, min_count=3):
    """整份语料编码成一维 id 张量（每首诗后面一个 <eos>），给字符级语言模型用。"""
    return _lm_tokens(split, min_count)


@lru_cache(maxsize=1)
def tone_table(min_seen=3):
    """字的平仄表：chinese-poetry 逐句平仄标注里，每个字被标成“平”还是“仄”的多数票。
    返回 {字: "平" 或 "仄"}；两种读音票数接近（多数不到 2/3）的字不收。只用训练集。"""
    cnt = {}
    for p in load_poems("train"):
        if not p["strains"]:
            continue
        for line, st in zip(p["lines"], p["strains"]):
            for c, t in zip(line, st):
                if t in "平仄":
                    d = cnt.setdefault(c, {"平": 0, "仄": 0})
                    d[t] += 1
    table = {}
    for c, d in cnt.items():
        n = d["平"] + d["仄"]
        if n >= min_seen:
            t = "平" if d["平"] >= d["仄"] else "仄"
            if d[t] / n >= 2 / 3:
                table[c] = t
    return table


def char_ngram_counts(split, n, min_count=None):
    """按字数 n 元组的出现次数（collections.Counter，键是长 n 的字符串）。
    每首诗单独数，不跨诗：前面补 n-1 个 "^"（诗的开头），后面补一个 "$"（诗的结尾）。"""
    counts = collections.Counter()
    for p in load_poems(split):
        s = "^" * (n - 1) + p["text"] + "$"
        counts.update(s[i:i + n] for i in range(len(s) - n + 1))
    return counts


def lm_tokens_from(texts, min_count=3):
    """把任意一组诗的正文（字符串列表，或带 "text" 的字典列表）编码成一维 id 张量，每首后面一个 <eos>。
    第 20 章用它构造“复制 20 遍”“七绝过采样”“过滤以后”这样的自定义语料。"""
    import torch
    v = vocab(min_count)
    ids = []
    for t in texts:
        ids += v.encode(t["text"] if isinstance(t, dict) else t)
        ids.append(v.eos)
    return torch.tensor(ids, dtype=torch.long)


def dedup_poems(poems):
    """按正文去重：正文完全相同的诗只留第一首（全唐诗里同一首诗常挂在几个作者名下）。
    做分类、配对这类有监督任务时，先去重再切分，免得同一首诗同时出现在训练集和测试集。"""
    seen, out = set(), []
    for p in poems:
        if p["text"] not in seen:
            seen.add(p["text"])
            out.append(p)
    return out
