# timeout: 120
# needs: ch00/0_2_hello_poem
"""读 0_2 的录制文件：有哪些视图、每个视图的字段和字节数、离 300 KB 上限还有多远。"""
import json
from pathlib import Path

from common.fmt import table
from common.rec import Rec

path = Path(__file__).with_name("0_2_hello_poem.rec.json")
data = json.loads(path.read_text(encoding="utf-8"))
total = path.stat().st_size
limit = 300 * 1024
assert total <= limit, f"录制文件 {total} 字节，超过 {limit}"

rows = []
for name, view in data["views"].items():
    fields = ", ".join(view.keys())
    size = len(json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode())
    rows.append([name, view["kind"], fields, size])

print(f"版本 {data['version']}；示例 {data['example']}；视图 {len(data['views'])} 个")
print(table(["视图", "类型", "字段", "字节"], rows, align=["l", "l", "l", "r"]))
print(f"整个文件 {total} 字节；上限 {limit} 字节，余量 {limit - total} 字节")

rec = Rec(__file__)
rec.table("rec", "实测 0-4 0_2 的录制文件里有什么", ["视图", "类型", "字段", "字节"], rows,
          align=["l", "l", "l", "r"],
          note=f"整个文件 {total} 字节，上限 {limit} 字节；字节数是该视图单独序列化后的长度")
rec.save()
