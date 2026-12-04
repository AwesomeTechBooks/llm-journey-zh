# needs: appd/0_1_build
"""按年份和主题聚合 108 篇论文，画出年度分布柱状图和主题×时期交叉表。"""
from collections import Counter

from catalog import TOPIC_META, TOPICS, load_papers
from common.fmt import pct, table
from common.rec import Rec

papers = load_papers()
n_total = len(papers)
by_year = Counter(p["year"] for p in papers)
all_years = list(range(min(by_year), max(by_year) + 1))

# 按阶段汇总
n_2003 = by_year[2003]
n_gap_years = sum(1 for y in range(2004, 2012) if by_year[y] == 0)
n_2012_2021 = sum(by_year[y] for y in range(2012, 2022))
n_2022_2024 = sum(by_year[y] for y in range(2022, 2025))
n_2025 = by_year[2025]
peak_year = max(by_year, key=lambda y: (by_year[y], y))

print(f"年份范围：{all_years[0]}–{all_years[-1]}（共 {len(all_years)} 年，其中 2004–2011 连续 {n_gap_years} 年为 0）")
print(f"峰值年份：{peak_year} 年（{by_year[peak_year]} 篇，占 {pct(by_year[peak_year] / n_total)}）")
print(f"阶段分布：2003 年 {n_2003} 篇（{pct(n_2003 / n_total)}）；"
      f"2012–2021 年 {n_2012_2021} 篇（{pct(n_2012_2021 / n_total)}）；"
      f"2022–2024 年 {n_2022_2024} 篇（{pct(n_2022_2024 / n_total)}）；"
      f"2025 年 {n_2025} 篇（{pct(n_2025 / n_total)}）")

# 非零年份逐年计数
year_rows = [[y, by_year[y], pct(by_year[y] / n_total)] for y in all_years if by_year[y] > 0]
print("\n有收录论文的年份分布：")
print(table(["年份", "篇数", "占比"], year_rows, align=["r", "r", "r"]))

# 主题 × 时期（早期分段 + 2022–2025 逐年）
buckets = [
    ("2003–15", range(2003, 2016)),
    ("2016–19", range(2016, 2020)),
    ("2020–21", range(2020, 2022)),
    ("2022", range(2022, 2023)),
    ("2023", range(2023, 2024)),
    ("2024", range(2024, 2025)),
    ("2025", range(2025, 2026)),
]
topic_rows = []
for topic in TOPICS:
    sub = [p["year"] for p in papers if p["topic"] == topic]
    name, _ = TOPIC_META[topic]
    row = [name] + [sum(1 for y in sub if y in rng) for _, rng in buckets] + [len(sub)]
    topic_rows.append(row)
totals = ["合计"] + [sum(by_year[y] for y in rng) for _, rng in buckets] + [n_total]
topic_rows.append(totals)

cols = ["主题"] + [label for label, _ in buckets] + ["合计"]
print("\n主题 × 时期分布：")
print(table(cols, topic_rows, align=["l"] + ["r"] * (len(cols) - 1)))

rec = Rec(__file__)
rec.bar("by_year", "2003–2025 每年收录论文数",
        [f"{y % 100:02d}" for y in all_years],
        [{"name": "论文数", "values": [by_year[y] for y in all_years]}],
        y={"label": "篇数", "min": 0},
        note="横轴为年份后两位（03 表示 2003，25 表示 2025）；按 arXiv 首次提交年统计，共 108 篇，2004–2011 为 0")
rec.table("by_topic", "各主题在不同时期的论文分布",
          cols, topic_rows, align=["l"] + ["r"] * (len(cols) - 1),
          note="2003–2021 按阶段合并，2022–2025 逐年展开；总计 108 篇")
rec.save()
