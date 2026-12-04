"""prefill 和 decode 分开计时：不同提示长度下的 TTFT 与单 token 生成耗时。"""
import torch

from bench import bench_generate, make_prompt_ids
from common.fmt import table
from common.hf import load
from common.rec import Rec
from common.train import device, seed_all

PROMPT_LENS = [16, 128, 512, 1024]
NEW_TOKENS = 32
WARMUP, REPS = 3, 5

seed_all(0)
dev = device()
tok, model = load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)

rows, results = [], []
for T in PROMPT_LENS:
    ids = make_prompt_ids(tok, T, batch=1, device=dev)
    r = bench_generate(model, ids, NEW_TOKENS, warmup=WARMUP, reps=REPS)
    results.append((T, r))
    rows.append([
        T,
        f"{r['ttft_ms']:.1f}",
        f"{r['tpot_ms']:.2f}",
        f"{r['decode_ms']:.1f}",
        f"{r['total_ms']:.1f}",
        f"{r['prefill_tps']:.0f}",
        f"{r['decode_tps']:.1f}",
    ])

print(f"Qwen3-0.6B（bf16，batch=1，各生成 {NEW_TOKENS} token，5 次中位数）：")
print(table(
    ["提示长度", "TTFT(ms)", "TPOT(ms)", "decode(ms)", "总耗时(ms)", "prefill(tok/s)", "decode(tok/s)"],
    rows,
    align=["r"] * 7,
))

# 额外测一组长生成：提示 512 token、生成 128 token（回应本章开头）
ids_512 = make_prompt_ids(tok, 512, batch=1, device=dev)
r_long = bench_generate(model, ids_512, 128, warmup=WARMUP, reps=REPS)
print(
    f"\n对照（提示 512 token，生成 128 token）："
    f"TTFT {r_long['ttft_ms']:.1f} ms，"
    f"decode {r_long['decode_ms']:.1f} ms（{r_long['decode_ms']/1000:.2f} 秒），"
    f"总耗时 {r_long['total_ms']/1000:.2f} 秒"
)

rec = Rec(__file__)
rec.curve(
    "ttft",
    "提示长度与两阶段耗时",
    [
        {"name": "TTFT（prefill）", "x": PROMPT_LENS, "y": [r["ttft_ms"] for _, r in results]},
        {"name": f"decode（{NEW_TOKENS - 1} 步合计）", "x": PROMPT_LENS, "y": [r["decode_ms"] for _, r in results]},
    ],
    x={"label": "提示长度（token）"},
    y={"label": "耗时（ms）", "min": 0},
    note="Qwen3-0.6B bf16，batch=1，各生成 32 token，5 次中位数",
)
rec.bar(
    "decode",
    "不同提示长度下的每 token 生成耗时（TPOT）",
    [f"{T} token" for T in PROMPT_LENS],
    [{"name": "TPOT", "values": [r["tpot_ms"] for _, r in results]}],
    y={"label": "单 token 耗时（ms）", "min": 0},
    note="Qwen3-0.6B bf16，batch=1，后 31 步平均，5 次中位数",
)
rec.save()
