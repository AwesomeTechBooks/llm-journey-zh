"""显存拷贝带宽实测与 decode 屋顶线：Qwen3-0.6B 与 Qwen3-1.7B 对比。"""
import gc

import torch

from bench import bench_generate, kv_bytes_per_token, make_prompt_ids, measure_copy_bandwidth, model_bytes
from common.fmt import pct, table
from common.hf import load
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all

COPY_MB = 1024
PROMPT_LEN = 64
NEW_TOKENS = 64
WARMUP, REPS = 3, 5

seed_all(0)
dev = device()

# 先测显存拷贝带宽，再依次测两个模型（同一进程连续运行，减少时钟波动）
copy_bw, copy_ms = measure_copy_bandwidth(size_mb=COPY_MB, warmup=15, reps=30, device=dev)
print(f"显存 copy_（{COPY_MB} MiB，读+写）：耗时 {copy_ms:.2f} ms，有效带宽 {copy_bw:.1f} GB/s")

rows = []
models_info = []
for name in ("Qwen3-0.6B", "Qwen3-1.7B"):
    tok, model = load(name, dtype=torch.bfloat16, device=dev)
    ids = make_prompt_ids(tok, PROMPT_LEN, batch=1, device=dev)
    r = bench_generate(model, ids, NEW_TOKENS, warmup=WARMUP, reps=REPS)

    n_params = count_params(model)
    w_bytes = model_bytes(model)
    # decode 期间序列长度从 PROMPT_LEN 涨到 PROMPT_LEN + NEW_TOKENS - 2，取中点算平均 KV 读取
    avg_ctx = PROMPT_LEN + (NEW_TOKENS - 2) / 2
    kv_bytes = avg_ctx * kv_bytes_per_token(model)
    # ANCHOR: roofline_calc
    bytes_per_tok = w_bytes + kv_bytes               # 每步读全部权重 + 当前 KV cache
    eff_bw = r["decode_tps"] * bytes_per_tok / 1e9   # 实测有效带宽（GB/s）
    ceiling_tps = (copy_bw * 1e9) / bytes_per_tok    # 带宽屋顶线上限（token/s）
    util = eff_bw / copy_bw                          # 占拷贝带宽的比例
    # ANCHOR_END: roofline_calc

    models_info.append({
        "name": name,
        "eff_bw": eff_bw,
        "tps": r["decode_tps"],
        "ceiling": ceiling_tps,
        "util": util,
    })
    rows.append([
        name,
        fmt_count(n_params),
        f"{w_bytes / 1e9:.2f}",
        f"{kv_bytes / 1e6:.1f}",
        f"{r['decode_tps']:.1f}",
        f"{ceiling_tps:.1f}",
        f"{eff_bw:.1f}",
        pct(util),
    ])

    del model, tok, ids
    gc.collect()
    torch.cuda.empty_cache()

print(f"\ndecode 带宽账（bf16，batch=1，提示 {PROMPT_LEN}、生成 {NEW_TOKENS} token，5 次中位数）：")
print(table(
    ["模型", "参数", "权重(GB)", "KV读(MB)", "实测(tok/s)", "上限(tok/s)", "有效带宽(GB/s)", "带宽占比"],
    rows,
))

rec = Rec(__file__)
rec.bar(
    "bandwidth",
    "显存拷贝带宽与 decode 实测有效带宽",
    ["显存 copy_", "Qwen3-0.6B", "Qwen3-1.7B"],
    [{"name": "有效带宽", "values": [copy_bw] + [m["eff_bw"] for m in models_info]}],
    y={"label": "带宽（GB/s）", "min": 0},
    note="copy_ 为 1024 MiB 读+写中位数；模型为 bf16 batch=1 decode 实测",
)
rec.bar(
    "roofline",
    "decode 速度：实测值与带宽上限",
    [m["name"] for m in models_info],
    [
        {"name": "实测速度", "values": [m["tps"] for m in models_info]},
        {"name": "带宽上限", "values": [m["ceiling"] for m in models_info]},
    ],
    y={"label": "生成速度（token/s）", "min": 0},
    note="带宽上限 = 实测拷贝带宽 / 每 token 需读字节数",
)
rec.save()
