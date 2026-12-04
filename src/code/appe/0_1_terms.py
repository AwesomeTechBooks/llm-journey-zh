# timeout: 120
"""读 terms.tsv：校验空行、字段、重名、章节号，以及术语是否真的在那一章出现。"""
import csv
import io
import re
import sys
from pathlib import Path

from common.fmt import table

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
PATH = HERE / "terms.tsv"
HEADER = ["中文", "English", "解释", "首次出现", "易混项"]


def visible(text):
    """去掉代码块、include/fig 标记、summary 文件名和延伸阅读，只留正文。"""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\{\{#[^}]*\}\}", " ", text)
    text = re.sub(r"<summary>.*?</summary>", " ", text, flags=re.S)
    text = text.split("## 延伸阅读")[0]
    return re.sub(r"<[^>]+>", " ", text)


def named(text, term):
    term = term.strip()
    if not term:
        return False
    if re.search(r"[\u4e00-\u9fff]", term):
        return term in text
    pattern = r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])"
    return re.search(pattern, text, re.I) is not None


def load(path):
    text = path.read_text(encoding="utf-8")
    blanks = sum(1 for line in text.splitlines() if not line.strip())
    rows = list(csv.reader(io.StringIO(text), delimiter="\t"))
    return blanks, rows


def main(path):
    blanks, rows = load(path)
    errors = []
    problems = {"空行": blanks, "列数不是 5": 0, "字段缺失": 0, "中文重复": 0,
                "英文重复（不同中文）": 0, "章节号无效": 0, "术语不在所标章节": 0,
                "未按首次出现排序": 0, "易混项不存在": 0, "易混链接不对称": 0, "条数超限": 0}
    if not rows or rows[0] != HEADER:
        errors.append(f"表头是 {rows[0] if rows else '空'}，应为 {HEADER}")
        return errors, problems, []

    term_rows = []
    for i, r in enumerate(rows[1:], 2):
        if not r:
            continue
        if len(r) != 5:
            problems["列数不是 5"] += 1
            errors.append(f"第 {i} 行有 {len(r)} 列")
            continue
        zh, en, exp, ch, conf = r
        if not zh or not en or not exp or not ch:
            problems["字段缺失"] += 1
            errors.append(f"第 {i} 行有空字段")
            continue
        try:
            n = int(ch)
        except ValueError:
            problems["章节号无效"] += 1
            errors.append(f"第 {i} 行章节号不是整数：{ch}")
            continue
        page = SRC / f"ch{n:02d}.md"
        if not 1 <= n <= 35 or not page.exists():
            problems["章节号无效"] += 1
            errors.append(f"第 {i} 行章节号 {n} 没有对应正文")
            continue
        text = visible(page.read_text(encoding="utf-8"))
        if not named(text, zh) and not named(text, en):
            problems["术语不在所标章节"] += 1
            errors.append(f"第 {i} 行“{zh}”不在第 {n} 章的正文里")
        term_rows.append([zh, en, exp, n, conf, i])

    order = [r[3] for r in term_rows]
    if order != sorted(order):
        problems["未按首次出现排序"] = 1
        errors.append("术语表没有按首次出现升序排列")

    names = {r[0] for r in term_rows}
    zh_count, en_count = {}, {}
    for r in term_rows:
        zh_count[r[0]] = zh_count.get(r[0], 0) + 1
        en_count[r[1].lower()] = en_count.get(r[1].lower(), 0) + 1
    for zh, k in zh_count.items():
        if k > 1:
            problems["中文重复"] += k - 1
            errors.append(f"中文“{zh}”出现 {k} 次")
    for en, k in en_count.items():
        if k > 1:
            problems["英文重复（不同中文）"] += k - 1
            errors.append(f"英文“{en}”出现 {k} 次")
    if len(term_rows) > 120:
        problems["条数超限"] = len(term_rows) - 120
        errors.append(f"共 {len(term_rows)} 条，超过 120")

    links = {r[0]: [c for c in r[4].split("|") if c] for r in term_rows}
    for zh, conf in links.items():
        for c in conf:
            if c not in names:
                problems["易混项不存在"] += 1
                errors.append(f"“{zh}”的易混项“{c}”不在表里")
            elif zh not in links.get(c, []):
                problems["易混链接不对称"] += 1
                errors.append(f"“{zh}”指向“{c}”，但“{c}”没有指回来")

    # 易混组：把互相指向的术语连成组
    seen, groups = set(), []
    for r in term_rows:
        if r[0] in seen:
            continue
        stack, group = [r[0]], []
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            group.append(x)
            stack += links.get(x, [])
        if len(group) > 1:
            groups.append(group)

    print(f"{path.name}：{len(term_rows)} 条，{len({r[3] for r in term_rows})} 章，{len(groups)} 组易混")
    print(table(["检查", "数量"], [[k, v] for k, v in problems.items()], ["l", "r"]))

    by_ch = {}
    for r in term_rows:
        by_ch.setdefault(r[3], []).append(r[0])
    top = sorted(by_ch.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]
    print("\n术语最多的 5 章")
    print(table(["章", "条数"], [[n, len(v)] for n, v in top], ["r", "r"]))

    chapters = sorted(int(p.stem[2:]) for p in SRC.glob("ch[0-9][0-9].md"))
    bottom = sorted(((len(by_ch.get(n, [])), n) for n in chapters))[:3]
    print("\n术语最少的 3 章")
    print(table(["章", "条数"], [[n, k] for k, n in bottom], ["r", "r"]))

    print("\n前 8 条")
    print(table(["中文", "English", "首次出现", "一句话解释"],
                [[r[0], r[1], r[3], r[2]] for r in term_rows[:8]], ["l", "l", "r", "l"]))

    if errors:
        print("\n错误：")
        for e in errors[:12]:
            print("  " + e)
    return errors, problems, term_rows


if __name__ == "__main__":
    errors, problems, term_rows = main(PATH)
    if errors:
        sys.exit(1)
    from common.rec import Rec
    rec = Rec(__file__)
    rec.table("terms", "术语表：中文、英文、首次出现和一句话解释",
              ["中文", "English", "首次出现", "一句话解释"],
              [[r[0], r[1], r[3], r[2]] for r in term_rows], align=["l", "l", "r", "l"],
              note=f"共 {len(term_rows)} 条；易混项见 E.3，这里不重复列。")
    rec.save()
