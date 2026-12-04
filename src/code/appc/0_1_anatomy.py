# needs: ch06/6_2_recite_attention
"""拆解第 6 章的一份 .rec.json：校验顶层与视图字段，统计各视图占用的字节数。"""
import json

from common.fmt import fmt_bytes, pct, table
from common.paths import CODE
from common.rec import MAX_BYTES, Rec
from validator import check_file, view_scale

REL = "ch06/6_2_recite_attention.rec.json"
path = CODE / REL

# ANCHOR: inspect
data, total_bytes = check_file(path, REL)
views = data["views"]
print(f"文件：{REL}（version={data['version']}，example={data['example']}）")
print(f"总大小：{total_bytes} 字节（{fmt_bytes(total_bytes)}），占 Rec 上限 {MAX_BYTES} 字节的 {pct(total_bytes / MAX_BYTES)}")

rows = []
views_sum = 0
for name, view in views.items():
    vb = len(json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    views_sum += vb
    extra = [k for k in view if k not in ("kind", "title", "note")]
    rows.append([name, view["kind"], view_scale(view), vb, pct(vb / total_bytes), ", ".join(extra)])
# ANCHOR_END: inspect

overhead = total_bytes - views_sum
rows.append(["外层包装", "-", "version/example/键名", overhead, pct(overhead / total_bytes), "version, example, views"])

cols = ["视图", "kind", "规模", "字节数", "占比", "专有字段"]
align = ["l", "l", "l", "r", "r", "l"]
print()
print(table(cols, rows, align=align))

rec = Rec(__file__)
rec.table("anatomy", "第 6 章录制文件的视图拆解", cols, rows, align=align,
          note=f"只读解析 {REL}，共 {total_bytes} 字节")
rec.save()
