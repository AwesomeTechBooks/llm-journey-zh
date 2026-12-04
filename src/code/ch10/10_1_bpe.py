# timeout: 300
"""在 10 万字唐诗上从零训练 BPE，看合并次数、预切分和 token/字的关系。"""
from collections import Counter

from bpe import BPE
from common.fmt import table
from common.poems import load_poems, sample
from common.rec import Rec

PUNCT = "，。！？；、："
SNAPS = [0, 100, 250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000]
SAMPLE = "床前明月光，\n疑是地上霜。\n举头望明月，\n低头思故乡。"


def line_pieces(poem):
    """把一首诗拆成“一句一行”，句末标点留在行内。"""
    text, pos, out = poem["text"], 0, []
    for line in poem["lines"]:
        pos += len(line)
        s = line
        while pos < len(text) and text[pos] in PUNCT:
            s += text[pos]
            pos += 1
        out.append(s)
    return out


def build_corpus(limit=100_000):
    poems, total = [], 0
    for p in load_poems("train"):
        s = "\n".join(line_pieces(p))
        if total + len(s) + 2 > limit:
            break
        poems.append(s)
        total += len(s) + 2
    return poems, "".join(s + "\n\n" for s in poems)


def words_by_line(poems):
    """按行预切分：每行一个词，换行各自成一个词，永远不参与合并。"""
    n_newline = sum(s.count("\n") for s in poems) + 2 * len(poems)
    segs = [line for s in poems for line in s.split("\n")] + ["\n"] * n_newline
    return [(list(w), f) for w, f in Counter(tuple(s) for s in segs).items()]


def words_by_poem(poems):
    """不按行切：整首诗（含行间和诗尾的换行）是一个词，合并可以跨行。"""
    return [(list(w), f) for w, f in Counter(tuple(s + "\n\n") for s in poems).items()]


def curve(bpe, text):
    values, done = [], 0
    for n in SNAPS:
        while len(bpe.merges) < n:
            bpe.merge_one()
        values.append(bpe.n_tokens / len(text))
    return values


def held_out(bpe, lines, n_merges):
    n_tokens = sum(len(bpe.encode(line, n_merges)) for line in lines)
    return n_tokens / sum(len(line) for line in lines)


poems, text = build_corpus()
n_newline = text.count("\n")
line_bpe = BPE(words_by_line(poems))
poem_bpe = BPE(words_by_poem(poems))
line_curve = curve(line_bpe, text)
poem_curve = curve(poem_bpe, text)

picks = sample(load_poems("test"), 100, seed=7)
lines = [line for p in picks for line in line_pieces(p)]

rows = []
for name, bpe, n, values in [("按行预切分", line_bpe, 2000, line_curve), ("按行预切分", line_bpe, 8000, line_curve),
                             ("不按行切分", poem_bpe, 2000, poem_curve), ("不按行切分", poem_bpe, 8000, poem_curve)]:
    cross = sum(1 for a, b, new in bpe.merges[:n] if "\n" in bpe.itos[new])
    rows.append([name, f"{n:,}", f"{bpe.initial + n:,}", f"{values[SNAPS.index(n)]:.3f}",
                 f"{held_out(bpe, lines, n):.3f}", f"{cross:,}"])

print(f"语料：{len(poems):,} 首、{len(text):,} 字（含 {n_newline:,} 个换行），初始符号 {line_bpe.initial:,} 个")
print(table(["切分方式", "合并次数", "词表", "训练 token/字", "每行输入 token/字", "跨行合并符号"], rows))
print("按行预切分学到的前几个符号：" + " ".join(line_bpe.itos[new] for a, b, new in line_bpe.merges[:10]))
cross = [poem_bpe.itos[new].replace("\n", "⏎") for a, b, new in poem_bpe.merges if "\n" in poem_bpe.itos[new]]
print("不按行切分学到的跨行符号（前 8 个）：" + " ".join(cross[:8]))

rec = Rec(__file__)
rec.curve("curve", "训练集的 token/字随合并次数的变化",
          [{"name": "按行预切分", "x": SNAPS, "y": line_curve},
           {"name": "不按行切分", "x": SNAPS, "y": poem_curve}],
          x={"label": "合并次数"}, y={"label": "token / 字", "min": 0.5, "max": 1.0},
          note=f"语料 {len(text):,} 字；两条线只差在换行能不能被并进相邻符号")

samples = []
for label, bpe, n in [("按字（0 次）", line_bpe, 0), ("按行·500 次", line_bpe, 500),
                      ("按行·2000 次", line_bpe, 2000), ("按行·8000 次", line_bpe, 8000),
                      ("不按行·2000 次", poem_bpe, 2000), ("不按行·8000 次", poem_bpe, 8000)]:
    ids = bpe.encode(SAMPLE, n)
    samples.append({"name": label,
                    "pieces": [{"text": bpe.itos[i].replace("\n", "⏎"), "id": i} for i in ids]})
print("同一首诗的 token 数：" + " / ".join(f"{s['name']} {len(s['pieces'])}" for s in samples))
rec.tokens("tokens", "同一首诗在不同合并次数下的切分", samples,
           note="⏎ 表示换行；按行的词表里换行永远单独成 token")
short = [[r[0].replace("按行预切分", "按行").replace("不按行切分", "不按行"), r[1], r[3], r[4], r[5]]
         for r in rows]
rec.table("table", "预切分方式和合并次数的影响", ["切分", "合并", "训练", "逐行", "跨行"],
          short, align=["l", "r", "r", "r", "r"],
          note="训练、逐行两列是 token/字；逐行 = 100 首测试诗逐句编码；跨行 = 含换行的合并符号数")
rec.save()
