"""读入论文快照，校验字段、清洗标题、按提交年月排序，并演示坏数据拦截。"""
import copy

from catalog import TOPIC_META, TOPICS, load_papers, read_raw_rows, validate_rows
from common.fmt import table
from common.rec import Rec

papers = load_papers()
n_total = len(papers)
n_arxiv = sum(1 for p in papers if p["arxiv"])
n_non_arxiv = n_total - n_arxiv
years = [p["year"] for p in papers]
print(f"快照共 {n_total} 篇（arXiv {n_arxiv} 篇，非 arXiv {n_non_arxiv} 篇），"
      f"年份 {min(years)}–{max(years)}，主题 {len(TOPICS)} 个")

# 按主题统计
counts_rows = []
for topic in TOPICS:
    sub = [p for p in papers if p["topic"] == topic]
    sub_arxiv = sum(1 for p in sub if p["arxiv"])
    sub_years = [p["year"] for p in sub]
    name, _ = TOPIC_META[topic]
    counts_rows.append([topic, name, len(sub), sub_arxiv, len(sub) - sub_arxiv,
                        f"{min(sub_years)}–{max(sub_years)}"])
counts_rows.append(["合计", "全部主题", n_total, n_arxiv, n_non_arxiv,
                    f"{min(years)}–{max(years)}"])

print()
print(table(["目录", "主题", "篇数", "arXiv", "非 arXiv", "起止年"],
            counts_rows, align=["l", "l", "r", "r", "r", "r"]))

print("\n非 arXiv 论文：")
for p in papers:
    if not p["arxiv"]:
        print(f"  {p['ym']}  [{p['topic']}]  {p['title']}")

# 弄坏它：在内存副本里注入 3 种典型脏数据，验证校验器不会静默放行
raw = read_raw_rows()
cases = [
    ("年份少一位（202）", lambda rs: rs[0].__setitem__("year", "202")),
    ("arXiv 编号重复", lambda rs: rs[2].__setitem__("arxiv", rs[1]["arxiv"])),
    ("文件名与编号不符", lambda rs: rs[1].__setitem__("file", "2012-rnn-wrong.pdf")),
]
print("\n坏数据校验测试：")
for label, mutate in cases:
    broken = copy.deepcopy(raw)
    mutate(broken)
    try:
        validate_rows(broken)
        print(f"  [未拦截] {label}")
    except ValueError as err:
        print(f"  [已拦截] {label} -> {err}")

# 录制：按主题汇总表 + 完整 108 篇按提交年月排序的年表
rec = Rec(__file__)
rec.table("counts", "108 篇论文按主题和编号来源汇总",
          ["目录", "主题", "篇数", "arXiv", "非 arXiv", "起止年"],
          counts_rows, align=["l", "l", "r", "r", "r", "r"],
          note="截至 2026-12-02 的 108 篇论文快照；非 arXiv 论文共 3 篇")

catalog_rows = [
    [i, p["ym"], p["arxiv"] if p["arxiv"] else "非 arXiv",
     TOPIC_META[p["topic"]][0], p["title"]]
    for i, p in enumerate(papers, 1)
]
rec.table("catalog", "完整论文年表（按提交年月排序）",
          ["#", "提交年月", "arXiv 编号", "主题", "标题"],
          catalog_rows, align=["r", "r", "r", "l", "l"],
          note="共 108 篇（截至 2026-12-02）；arXiv 论文按首次提交年月（YYMM）排序，非 arXiv 按公开发布月排入")
rec.save()
