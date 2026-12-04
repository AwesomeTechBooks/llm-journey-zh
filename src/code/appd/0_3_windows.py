# needs: appd/0_1_build
"""统计 10 个主题的起止年、跨度、篇数和近两年新增，对应正文章节。"""
from collections import Counter

from catalog import TOPIC_META, TOPICS, load_papers
from common.fmt import pct, table
from common.rec import Rec

papers = load_papers()
all_years = list(range(min(p["year"] for p in papers), max(p["year"] for p in papers) + 1))

win_rows = []
heat_rows = []
heat_matrix = []
for topic in TOPICS:
    sub = [p["year"] for p in papers if p["topic"] == topic]
    by_y = Counter(sub)
    first, last = min(sub), max(sub)
    span = last - first + 1
    count = len(sub)
    recent = sum(1 for y in sub if y >= 2024)
    name, chapters = TOPIC_META[topic]
    win_rows.append([name, first, last, span, count, recent, chapters])
    heat_rows.append(name)
    heat_matrix.append([by_y[y] for y in all_years])

print(table(["主题", "最早年", "最晚年", "跨度(年)", "篇数", "2024–2025", "对应章节"],
            win_rows, align=["l", "r", "r", "r", "r", "r", "l"]))

longest = max(win_rows, key=lambda r: r[3])
shortest = min(win_rows, key=lambda r: r[3])
densest = max(win_rows, key=lambda r: r[4] / r[3])
active_2025 = [r[0] for r in win_rows if r[2] == 2025]
stopped_before_2024 = [r[0] for r in win_rows if r[2] < 2024]
recent_total = sum(r[5] for r in win_rows)

print(f"\n跨度最长：{longest[0]}（{longest[1]}–{longest[2]}，{longest[3]} 年，{longest[4]} 篇）")
print(f"窗口最短：{shortest[0]}（{shortest[1]}–{shortest[2]}，{shortest[3]} 年，{shortest[4]} 篇）")
print(f"年均密度最高：{densest[0]}（{densest[4] / densest[3]:.1f} 篇/年）")
print(f"2024 前已收口（{len(stopped_before_2024)} 个）：{'、'.join(stopped_before_2024)}")
print(f"2025 仍有新增（{len(active_2025)} 个）：{'、'.join(active_2025)}")
print(f"2024–2025 合计：{recent_total} 篇（占 {pct(recent_total / len(papers))}）")

rec = Rec(__file__)
rec.table("windows", "10 个主题的年份窗口期与正文章节对应",
          ["主题", "最早年", "最晚年", "跨度（年）", "篇数", "2024–2025", "对应章节"],
          win_rows, align=["l", "r", "r", "r", "r", "r", "l"],
          note="跨度按最晚年减最早年加 1 计算；截至 2026-12-02 的 108 篇快照")
max_cell = max(max(row) for row in heat_matrix)
rec.heat("timeline", "10 个主题在 2003–2025 各年的论文分布",
         [{"name": "收录篇数", "rows": heat_rows,
           "cols": [f"{y % 100:02d}" for y in all_years],
           "values": heat_matrix}],
         row_label="主题", col_label="年份（后两位）", range=[0, max_cell],
         note="横轴为年份后两位（03–25），格内数值为该主题当年收录篇数；截至 2026-12-02 快照")
rec.save()
