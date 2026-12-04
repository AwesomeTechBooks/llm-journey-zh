"""把权重精度从 bf16 换成 fp32：权重和字节数翻倍，decode 和 prefill 各慢多少？"""
import gc

import torch

from bench import bench_generate, kv_bytes_per_token, make_prompt_ids, model_bytes
from common.fmt import table
from common.hf import load
from common.rec import Rec
from common.train import device, seed_all

PROMPT_DEC = 64
NEW_DEC = 64
PROMPT_PRE = 512
BATCH_PRE = 4
WARMUP, REPS = 3, 5

seed_all(0)
dev = device()

configs = [
    ("0.6B bf16", "Qwen3-0.6B", torch.bfloat16),
    ("0.6B fp32", "Qwen3-0.6B", torch.float32),
    ("1.7B bf16", "Qwen3-1.7B", torch.bfloat16),
]

rows, res = [], []
for label, name, dtype in configs:
    tok, model = load(name, dtype=dtype, device=dev)
    w_gb = model_bytes(model) / 1e9
    kv_kb = kv_bytes_per_token(model) / 1024

    # 1. decode 场景（batch=1）
    ids_dec = make_prompt_ids(tok, PROMPT_DEC, batch=1, device=dev)
    r_dec = bench_generate(model, ids_dec, NEW_DEC, warmup=WARMUP, reps=REPS)
    peak_gb = r_dec["peak_bytes"] / (1024 ** 3)

    # 2. prefill 场景（batch=4, T=512，一次性处理 2048 token）
    ids_pre = make_prompt_ids(tok, PROMPT_PRE, batch=BATCH_PRE, device=dev)
    r_pre = bench_generate(model, ids_pre, 2, warmup=WARMUP, reps=REPS)

    res.append({
        "label": label,
        "w_gb": w_gb,
        "decode_tps": r_dec["decode_tps"],
        "tpot_ms": r_dec["tpot_ms"],
        "prefill_tps": r_pre["prefill_tps"],
        "peak_gb": peak_gb,
    })
    rows.append([
        label,
        f"{w_gb:.2f}",
        f"{kv_kb:.0f}",
        f"{r_dec['decode_tps']:.1f}",
        f"{r_dec['tpot_ms']:.2f}",
        f"{r_pre['prefill_tps']:.0f}",
        f"{peak_gb:.2f}",
    ])

    del model, tok, ids_dec, ids_pre
    gc.collect()
    torch.cuda.empty_cache()

print("精度与规模对照（decode 为 batch=1 生成 64 token；prefill 为 batch=4 × 512 token）：")
print(table(
    ["配置", "权重(GB)", "KV/tok(KiB)", "decode(tok/s)", "TPOT(ms)", "prefill(tok/s)", "峰值显存(GiB)"],
    rows,
))

b16, f32, m17 = res
print(f"\n0.6B fp32 / bf16：权重 {f32['w_gb']/b16['w_gb']:.2f} 倍，"
      f"decode 速度 {f32['decode_tps']/b16['decode_tps']:.2f} 倍，"
      f"prefill 速度 {f32['prefill_tps']/b16['prefill_tps']:.2f} 倍")
print(f"1.7B / 0.6B（bf16）：权重 {m17['w_gb']/b16['w_gb']:.2f} 倍，"
      f"decode 速度 {m17['decode_tps']/b16['decode_tps']:.2f} 倍，"
      f"prefill 速度 {m17['prefill_tps']/b16['prefill_tps']:.2f} 倍")

rec = Rec(__file__)
rec.bar(
    "fp32",
    "不同精度与规模的 decode 生成速度",
    [r["label"] for r in res],
    [{"name": "decode 速度", "values": [r["decode_tps"] for r in res]}],
    y={"label": "生成速度（token/s）", "min": 0},
    note="batch=1，提示 64 token，生成 64 token，5 次中位数",
)
rec.bar(
    "prefill_cmp",
    "不同精度与规模的 prefill 吞吐",
    [r["label"] for r in res],
    [{"name": "prefill 吞吐", "values": [r["prefill_tps"] for r in res]}],
    y={"label": "处理速度（token/s）", "min": 0},
    note="batch=4 × 提示 512 token（共 2048 token），5 次中位数",
)
rec.save()
