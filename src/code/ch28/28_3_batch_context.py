"""batch 和上下文长度对吞吐、单步延迟和峰值显存的影响。"""
import torch

from bench import bench_generate, kv_bytes_per_token, make_prompt_ids
from common.fmt import table
from common.hf import load
from common.rec import Rec
from common.train import device, seed_all

BATCHES = [1, 2, 4, 8, 16]
CONTEXTS = [128, 512, 1024]
NEW_TOKENS = 16
WARMUP, REPS = 3, 5

seed_all(0)
dev = device()
tok, model = load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
kv_per_tok = kv_bytes_per_token(model)

rows = []
tps_by_ctx = {c: [] for c in CONTEXTS}
mem_by_ctx = {c: [] for c in CONTEXTS}

for ctx in CONTEXTS:
    for b in BATCHES:
        ids = make_prompt_ids(tok, ctx, batch=b, device=dev)
        r = bench_generate(model, ids, NEW_TOKENS, warmup=WARMUP, reps=REPS)
        del ids
        torch.cuda.empty_cache()

        # prefill 产出第 1 个 token，后续只有 NEW_TOKENS - 1 步 decode，最终缓存长度 ctx + NEW_TOKENS - 1
        kv_mb = b * (ctx + NEW_TOKENS - 1) * kv_per_tok / (1024 ** 2)
        peak_gb = r["peak_bytes"] / (1024 ** 3)
        tps_by_ctx[ctx].append(r["decode_tps"])
        mem_by_ctx[ctx].append(peak_gb)
        rows.append([
            ctx,
            b,
            f"{r['decode_tps']:.1f}",
            f"{r['tpot_ms']:.2f}",
            f"{r['ttft_ms']:.1f}",
            f"{kv_mb:.0f}",
            f"{peak_gb:.2f}",
        ])

print(f"Qwen3-0.6B（bf16，各生成 {NEW_TOKENS} token，每 token KV = {kv_per_tok // 1024} KiB，5 次中位数）：")
print(table(
    ["上下文", "batch", "总吞吐(tok/s)", "TPOT(ms)", "TTFT(ms)", "理论KV(MiB)", "峰值显存(GiB)"],
    rows,
    align=["r"] * 7,
))

rec = Rec(__file__)
rec.curve(
    "batch",
    "decode 总吞吐随 batch 和上下文的变化",
    [{"name": f"上下文 {c}", "x": BATCHES, "y": tps_by_ctx[c]} for c in CONTEXTS],
    x={"label": "批大小（batch）"},
    y={"label": "总吞吐（token/s）", "min": 0},
    note="Qwen3-0.6B bf16，各生成 16 token，总吞吐 = batch × 单条速度",
)
rec.bar(
    "memory",
    "峰值显存随 batch 和上下文的变化",
    [f"batch {b}" for b in BATCHES],
    [{"name": f"上下文 {c}", "values": mem_by_ctx[c]} for c in CONTEXTS],
    y={"label": "峰值显存（GiB）", "min": 0},
    note="Qwen3-0.6B bf16，PyTorch 峰值分配显存（权重、KV cache 与激活）",
)
rec.save()
