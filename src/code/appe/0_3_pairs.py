# timeout: 120
# needs: appe/0_1_terms
"""找同名术语对（同一英文名或同一中文名），并按“易混项”把术语连成组。"""
import csv
import re
import sys
from pathlib import Path

from common.fmt import table
from common.rec import Rec

HERE = Path(__file__).resolve().parent
PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "terms.tsv"
GROUP_NAME = {
    frozenset(("困惑度", "交叉熵")): "概率打分",
    frozenset(("token", "字", "词")): "切分单位",
    frozenset(("量化", "蒸馏", "剪枝")): "压缩手段",
    frozenset(("预训练", "微调", "后训练")): "训练阶段",
    frozenset(("注意力", "自注意力")): "注意力",
    frozenset(("编码器", "解码器")): "编解码",
    frozenset(("贪心", "束搜索")): "搜索",
    frozenset(("加性注意力", "点积注意力")): "打分函数",
    frozenset(("静态批处理", "连续批处理")): "批处理",
    frozenset(("分组查询注意力", "多头潜注意力")): "KV cache 压缩",
    frozenset(("舍入误差", "截断误差")): "量化误差",
    frozenset(("位置编码", "正弦位置编码", "旋转位置编码")): "位置编码",
}

GROUP_SEQ = ["切分单位", "概率打分", "压缩手段", "训练阶段", "注意力", "编解码",
             "搜索", "打分函数", "位置编码", "KV cache 压缩", "批处理", "量化误差"]
GROUP_ORDER = {
    "切分单位": ["token", "字", "词"],
    "概率打分": ["困惑度", "交叉熵"],
    "压缩手段": ["量化", "蒸馏", "剪枝"],
    "训练阶段": ["预训练", "微调", "后训练"],
    "搜索": ["贪心", "束搜索"],
    "批处理": ["静态批处理", "连续批处理"],
    "量化误差": ["舍入误差", "截断误差"],
    "位置编码": ["位置编码", "正弦位置编码", "旋转位置编码"],
    "注意力": ["注意力", "自注意力"],
    "编解码": ["编码器", "解码器"],
    "打分函数": ["加性注意力", "点积注意力"],
    "KV cache 压缩": ["分组查询注意力", "多头潜注意力"],
}


def group_label(g):
    return GROUP_NAME.get(frozenset(r["中文"] for r in g), "其他")


def group_sort(g):
    order = {name: i for i, name in enumerate(GROUP_ORDER.get(group_label(g), []))}
    return sorted(g, key=lambda q: (order.get(q["中文"], 99), q["中文"]))


def norm_en(s):
    return re.sub(r"[\s_\-]+", " ", s.strip().lower())


with PATH.open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
for r in rows:
    r["首次出现"] = int(r["首次出现"])


def name_groups(rows):
    """同一个英文名对应不同中文，或同一个中文对应不同英文。"""
    by_en, by_zh = {}, {}
    for r in rows:
        by_en.setdefault(norm_en(r["English"]), []).append(r)
        by_zh.setdefault(r["中文"], []).append(r)
    en = [g for g in by_en.values() if len({r["中文"] for r in g}) > 1]
    zh = [g for g in by_zh.values() if len({norm_en(r["English"]) for r in g}) > 1]
    return en, zh


def components(rows):
    links = {r["中文"]: [c for c in r["易混项"].split("|") if c] for r in rows}
    by_zh = {r["中文"]: r for r in rows}
    seen, out = set(), []
    for r in rows:
        if r["中文"] in seen or not links[r["中文"]]:
            continue
        stack, group = [r["中文"]], []
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            group.append(by_zh[x])
            stack += links.get(x, [])
        if len(group) > 1:
            out.append(group_sort(group))
    seq = {name: i for i, name in enumerate(GROUP_SEQ)}
    out.sort(key=lambda g: seq.get(group_label(g), 99))
    return out


en_groups, zh_groups = name_groups(rows)
groups = components(rows)
print(f"{PATH.name}：{len(rows)} 条术语")
print(f"同名检查：英文同名 {len(en_groups)} 组，中文同名 {len(zh_groups)} 组")
for g in en_groups:
    print("  英文同名：" + " / ".join(r["中文"] for r in g))
for g in zh_groups:
    print("  中文同名：" + " / ".join(r["English"] for r in g))
if en_groups or zh_groups:
    print("  提示：要么统一译名，要么在解释里区分。")
print(f"易混组 {len(groups)} 组，{sum(len(g) for g in groups)} 条术语")
print(table(["组", "条数"], [[group_label(g), len(g)] for g in groups],
            ["l", "r"]))

pairs = []
for g in groups:
    label = group_label(g)
    for j, r in enumerate(g):
        term = f'{r["中文"]} / {r["English"]}'
        pairs.append([f"{label}：{term}" if j == 0 else term, r["首次出现"], r["解释"]])

print("\n前 6 行")
print(table(["组 / 术语（中 / 英）", "首次出现"], [r[:2] for r in pairs[:6]], ["l", "r"]))

# 自检：把“自注意力”的英文改成 attention，看同名检查能不能抓到
bad = [dict(r) for r in rows]
for r in bad:
    if r["中文"] == "自注意力":
        r["English"] = "attention"
bad_en, _ = name_groups(bad)
print("\n自检：把“自注意力”的 English 改成 attention")
print(f"  英文同名 {len(bad_en)} 组，涉及 {sum(len(g) for g in bad_en)} 条术语")
for g in bad_en:
    print("  " + " / ".join(r["中文"] for r in g) + "：要么统一译名，要么在解释里区分")

rec = Rec(__file__)
rec.table("pairs", "容易混的术语组", ["组 / 术语（中 / 英）", "首次出现", "一句话解释"], pairs,
          align=["l", "r", "l"], note="组名写在每组第一行前面；组内按概念顺序排。")
rec.save()
