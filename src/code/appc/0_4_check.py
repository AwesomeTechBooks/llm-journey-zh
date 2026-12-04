# mode: fail
# needs: appc/0_1_anatomy
# needs: appc/0_2_toy_rec
# needs: appc/0_3_budget
"""扫描目录校验所有 .rec.json，再用 NaN 和“少一格”两例演示为什么不能手改。"""
import json
from pathlib import Path

from common.fmt import fmt_bytes, table
from common.rec import Rec
from validator import check_file, check_text

here = Path(__file__).resolve().parent
own_rec = Path(__file__).with_suffix(".rec.json").name

rows = []
for path in sorted(here.glob("*.rec.json")):
    if path.name == own_rec:
        continue
    data, nbytes = check_file(path, path.name)
    rows.append([path.name, data["version"], len(data["views"]), fmt_bytes(nbytes), "通过"])

cols = ["文件", "版本", "视图数", "大小", "结果"]
align = ["l", "r", "r", "r", "l"]
print("目录校验结果（appc）：")
print(table(cols, rows, align=align))

rec = Rec(__file__)
rec.table("check", "附录 C 录制文件校验结果", cols, rows, align=align,
          note="扫描 src/code/appc 下的其余录制文件，逐项校验版本、结构、数值与大小")
rec.save()

# 弄坏它 1：把概率改成 NaN，录制器和校验器都会拒绝
print("\n[反例 1] 概率里混入 NaN：")
tmp = Rec(__file__)
try:
    tmp.gen("bad", "坏视图", ["床"], [{"cands": [["前", float("nan")]], "chosen": "前"}])
except ValueError as exc:
    print(f"  Rec 拒绝：{exc}")

bad_nan_json = json.dumps({
    "version": 1,
    "example": "appc/bad",
    "views": {"bad": {"kind": "gen", "title": "坏视图", "prompt": ["床"],
                      "steps": [{"cands": [["前", float("nan")]], "chosen": "前"}]}},
}, ensure_ascii=False, separators=(",", ":"))
try:
    check_text(bad_nan_json, "手改NaN.rec.json")
except ValueError as exc:
    print(f"  校验器拒绝：{exc}")

# 弄坏它 2：把 0_2_toy_rec.rec.json 的 hidden 矩阵第 0 行删掉一格，不捕获，直接报错退出
print("\n[反例 2] 把 0_2_toy_rec 的 hidden 矩阵第 0 行删掉一格：")
toy_data = json.loads((here / "0_2_toy_rec.rec.json").read_text(encoding="utf-8"))
toy_data["views"]["hidden"]["samples"][0]["values"][0].pop()
broken_json = json.dumps(toy_data, ensure_ascii=False, separators=(",", ":"))
check_text(broken_json, "0_2_toy_rec.rec.json（删去一格）")
