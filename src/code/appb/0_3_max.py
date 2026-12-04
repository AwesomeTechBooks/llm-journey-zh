# timeout: 120
# needs: ch21/21_6_oom
# expect: 248
"""B.3：在 d=64L 的诗 GPT 家族里扫参数规模，找 8 GB 卡上的边界。"""
from common.fmt import table
from common.poems import vocab
from common.rec import Rec
from common.train import fmt_count
from estimator import (bytes_per_param, find_max, gpt_param_count, load_qwen_config,
                       model_bytes, qwen_parts, scan_curve)

BATCH, CTX = 32, 128
BUDGET = 7.5
GB = 1024 ** 3
V = len(vocab())

cases = [
    ("autocast", "autocast", 1.0),
    ("无主副本", "no_master", 1.0),
    ("纯 bf16", "pure_bf16", 1.0),
    ("激活重算", "autocast", 0.25),
    ("LoRA", "lora", 1.0),
    ("4 位 LoRA", "qlora", 1.0),
]

print(f"扫描：d=64L 的诗 GPT 家族，词表 {V}，批 {BATCH}×{CTX}，预算 {BUDGET:.2f} GB")
rows, caps = [], {}
for label, mode, recompute in cases:
    best = find_max(bytes_per_param(mode), BATCH, CTX, V, BUDGET, recompute)
    caps[label] = best
    rows.append([
        label,
        f"{bytes_per_param(mode):.2f}",
        "无重算" if recompute == 1.0 else "×0.25",
        fmt_count(best["n"]),
        f"{best['mem']:.2f} GB",
    ])

header = ["写法", "静态 B/参数", "激活", "上限参数", "上限时显存"]
print(table(header, rows))

full = caps["autocast"]
full128 = find_max(bytes_per_param("autocast"), 128, CTX, V, BUDGET)
print(f"批大小的影响：全量 16 B 在批 32 时上限 {fmt_count(full['n'])}，批 128 时 "
      f"{fmt_count(full128['n'])}")

# 第 21 章的两个失败点
cfg = load_qwen_config()
qwen_n = sum(qwen_parts(cfg).values())
qwen_static = 16 * qwen_n
print(f"Qwen3-0.6B：{fmt_count(qwen_n)} 参数，16 B/参数静态 {qwen_static / GB:.2f} GB，"
      f"已经超过 {BUDGET:.2f} GB")
qwen_lora = model_bytes(qwen_n, BATCH, CTX, 28, 1024, 151936, bytes_per_param("lora"))
qwen_qlora = model_bytes(qwen_n, BATCH, CTX, 28, 1024, 151936, bytes_per_param("qlora"))
qwen_logits = 4 * BATCH * CTX * 151936
print(f"Qwen3-0.6B 按真实词表 151,936：批 {BATCH}×{CTX} 的 logits {qwen_logits / GB:.2f} GB，"
      f"LoRA {qwen_lora / GB:.2f} GB，4 位 {qwen_qlora / GB:.2f} GB")
n309 = gpt_param_count(V, 512, 1024, 24)
m309 = model_bytes(n309, 64, 512, 24, 1024, V, 16.0)
print(f"309M 诗 GPT（24 层，d=1024）批 64×512：公式 {m309 / GB:.2f} GB，"
      f"第 21 章实测 OOM")

LAYERS = 28
xs, y_full = scan_curve(bytes_per_param("autocast"), BATCH, CTX, V, max_layers=LAYERS)
_, y_128 = scan_curve(bytes_per_param("autocast"), 128, CTX, V, max_layers=LAYERS)
_, y_re = scan_curve(bytes_per_param("autocast"), BATCH, CTX, V, recompute=0.25, max_layers=LAYERS)
_, y_lora = scan_curve(bytes_per_param("lora"), BATCH, CTX, V, max_layers=LAYERS)
_, y_qlora = scan_curve(bytes_per_param("qlora"), BATCH, CTX, V, max_layers=LAYERS)

rec = Rec(__file__)
rec.table(
    "max",
    "8 GB 卡上的参数上限（批 32×128）",
    header,
    rows,
    align=["l", "r", "r", "r", "r"],
    note="按 d=64L 家族扫描，预算 7.50 GB；LoRA 假设可训练参数占 1%",
)
rec.curve(
    "memory_curve",
    "峰值显存随参数规模的变化",
    [
        {"name": "全量 B32", "x": xs, "y": y_full},
        {"name": "全量 B128", "x": xs, "y": y_128},
        {"name": "重算 B32", "x": xs, "y": y_re},
        {"name": "LoRA B32", "x": xs, "y": y_lora},
        {"name": "4 位 B32", "x": xs, "y": y_qlora},
    ],
    x={"label": "参数量（M）"},
    y={"label": "峰值显存（GB，对数）", "log": True, "min": 0.08, "max": 80,
       "ref": [{"y": BUDGET, "label": f"可用 {BUDGET:.2f} GB"}]},
    marks=[{"x": qwen_n / 1e6, "label": "Qwen 的 596M"}],
    note="按 d=64L 家族；除标注外批 32×128；纵轴对数，线越过 7.50 GB 就是装不下",
)
rec.save()
