# timeout: 120
# needs: appe/0_1_terms
"""按章节聚合 terms.tsv，算每个部分、每一章有多少条术语。"""
import csv
import re
from pathlib import Path

from common.fmt import table
from common.rec import Rec

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
PATH = HERE / "terms.tsv"

PARTS = [
    (1, 2, "一 语言模型"),
    (3, 5, "二 循环"),
    (6, 10, "三 注意力"),
    (11, 14, "四 BERT/GPT"),
    (15, 19, "五 现代结构"),
    (20, 23, "六 预训练"),
    (24, 27, "七 后训练"),
    (28, 29, "八 推理"),
    (30, 31, "九 量化"),
    (32, 35, "十 现在"),
]


def chapter_title(n):
    line = (SRC / f"ch{n:02d}.md").read_text(encoding="utf-8").splitlines()[0]
    return re.sub(r"^# 第 \d+ 章\s*", "", line).strip()


with PATH.open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

count = {}
for r in rows:
    n = int(r["首次出现"])
    count[n] = count.get(n, 0) + 1

chapters = sorted(int(p.stem[2:]) for p in SRC.glob("ch[0-9][0-9].md"))
part_rows, part_values = [], []
for lo, hi, name in PARTS:
    k = sum(1 for n in chapters if lo <= n <= hi)
    v = sum(count.get(n, 0) for n in chapters if lo <= n <= hi)
    part_rows.append([name, k, v])
    part_values.append(v)

print(f"{len(chapters)} 章正文，{len(rows)} 条术语，{sum(1 for n in chapters if count.get(n))} 章有条目")
print(table(["部分", "章数", "术语数"], part_rows, ["l", "r", "r"]))

top = sorted(((count.get(n, 0), n) for n in chapters), key=lambda x: (-x[0], x[1]))[:6]
print("\n术语最密的 6 章")
print(table(["章", "标题", "条数"], [[n, chapter_title(n), c] for c, n in top], ["r", "l", "r"]))

index_rows = [[n, chapter_title(n), count.get(n, 0)] for n in chapters]
rec = Rec(__file__)
rec.bar("by_part", "十个部分的术语数",
        [name for _lo, _hi, name in PARTS],
        [{"name": "术语数", "values": part_values}],
        y={"label": "条", "min": 0}, horizontal=True,
        note="按首次出现章节归入部分。")
rec.table("index", "每章的术语数", ["章", "标题", "术语数"], index_rows,
          align=["r", "l", "r"], note="章按正文顺序排列，标题取自各章第一行。")
rec.save()
