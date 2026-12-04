# timeout: 120
# needs: ch21/21_2_memory_parts
# expect: 847.06
"""B.2：13M / 28M / 90M 三档的四项显存，和第 21 章同批次的实测峰值比。"""
import json

from common.fmt import table
from common.paths import CODE
from common.poems import vocab
from common.rec import Rec
from estimator import activation_bytes, gpt_param_count, parse_size, state_parts

BATCH = 32
CTX = 128
MB = 1024 ** 2
GB = 1024 ** 3
V = len(vocab())
SIZES = [("13M", 384, 6), ("28M", 512, 8), ("90M", 768, 12)]

# 第 21 章 21_2 在同一个批 32×128 下测的稳态峰值（读录制里的表，不解析自由文本）
rec21 = json.loads((CODE / "ch21" / "21_2_memory_parts.rec.json").read_text(encoding="utf-8"))
measured = {}
for row in rec21["views"]["vs_formula"]["rows"]:
    if row[0].startswith("13M"):
        measured["13M"] = parse_size(row[7])
    elif row[0] == "90M（autocast）":
        measured["90M"] = parse_size(row[7])

print(f"从第 21 章读到的同批次实测（批 {BATCH}×{CTX}）："
      f"13M {measured['13M'] / MB:.2f} MB，90M {measured['90M'] / GB:.2f} GB")

rows, detail = [], {}
for label, d, n_layer in SIZES:
    n = gpt_param_count(V, CTX, d, n_layer)
    p, g, o = state_parts(n)
    act = activation_bytes(BATCH, CTX, n_layer, d, V)
    total = p + g + o + act
    broken = p + g + act
    detail[label] = (n, total, broken)
    m = measured.get(label)
    rows.append([
        label,
        f"{p / MB:.1f}", f"{g / MB:.1f}", f"{o / MB:.1f}", f"{act / MB:.1f}",
        f"{total / MB:.1f}",
        f"{m / MB:.0f}" if m else "预测",
    ])

header = ["规模", "参数", "梯度", "优化器", "激活", "合计", "实测"]
print(table(header, rows))

for label in ("13M", "90M"):
    n, total, broken = detail[label]
    m = measured[label]
    print(f"{label}：公式 {total / GB:.2f} GB，实测 {m / GB:.2f} GB，"
          f"实测高 {(m / total - 1) * 100:.0f}%；漏算优化器 {broken / GB:.2f} GB，"
          f"比实测低 {(1 - broken / m) * 100:.0f}%")
print(f"28M：公式 {detail['28M'][1] / GB:.2f} GB（第 21 章没有同批次实测，标为预测）")

n13 = detail["13M"][0]
act64 = activation_bytes(64, CTX, 6, 384, V)
print(f"13M 批 64×128：权重 {2 * n13 / GB:.2f} GB，梯度 {2 * n13 / GB:.2f} GB，"
      f"Adam {8 * n13 / GB:.2f} GB，激活 {act64 / GB:.2f} GB，"
      f"合计（12 B/参数）{(12 * n13 + act64) / GB:.2f} GB")

rec = Rec(__file__)
rec.table(
    "memory",
    "三档诗 GPT 的显存四块（公式）与第 21 章实测",
    header,
    rows,
    align=["l", "r", "r", "r", "r", "r", "r"],
    note=f"单位 MB；实测列是第 21 章同批次值；前三块 16 B/参数；激活 42 B·T·L·d + logits",
)
cats = ["13M", "90M"]
rec.bar(
    "predicted_vs_measured",
    "预测和实测：13M 与 90M（批 32×128）",
    cats,
    [
        {"name": "第 21 章实测", "values": [measured[c] / GB for c in cats]},
        {"name": "公式（16 B/参数）", "values": [detail[c][1] / GB for c in cats]},
        {"name": "公式（漏算优化器）", "values": [detail[c][2] / GB for c in cats]},
    ],
    y={"label": "峰值显存（GB）", "min": 0},
    note=f"28M 没有同批次实测，只进表不进图；柱高按 {BATCH}×{CTX} 的公式（本机对照第 21 章）",
)
rec.save()
