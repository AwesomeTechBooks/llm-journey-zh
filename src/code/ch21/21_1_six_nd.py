"""6ND 算力账：四个尺寸的诗 GPT 各跑 50 步，算吞吐、TFLOP/s 和 MFU。"""
import torch

from budget import SIZES, clear_cuda, make_gpt, measure_peak_bf16, non_emb_params
from common.fmt import fmt_bytes, pct, table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import Timer, count_params, device, fmt_count, lm_batches, seed_all

STEPS = 50          # 四个尺寸各计 50 步
WARMUP = 5
BATCH = 64
CTX = 128

seed_all(0)
dev = device()
v = vocab()
tokens = lm_tokens("train")

peak_tflops = measure_peak_bf16(device=dev)
print(f"本机 bf16 4096×4096 矩阵乘实测峰值：{peak_tflops:.1f} TFLOP/s")
print(f"配置：批 {BATCH} × 长度 {CTX}（每步 D = {BATCH * CTX} token），bf16 autocast，计 {STEPS} 步")

# ANCHOR: six_nd
def bench_size(spec):
    clear_cuda()
    model = make_gpt(len(v), ctx=CTX, **spec).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=True)
    gen = torch.Generator().manual_seed(0)
    n_tot, n_non = count_params(model), non_emb_params(model)
    D = BATCH * CTX
    for _ in range(WARMUP):
        x, y = lm_batches(tokens, BATCH, CTX, gen, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    torch.cuda.reset_peak_memory_stats()
    with Timer() as t:
        for _ in range(STEPS):
            x, y = lm_batches(tokens, BATCH, CTX, gen, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    sec = t.seconds / STEPS
    tflops = (6.0 * n_non * D) / sec / 1e12          # C ≈ 6ND
    peak_mem = torch.cuda.max_memory_allocated()
    del model, opt
    clear_cuda()
    return n_tot, n_non, sec, D / sec, tflops, tflops / peak_tflops, peak_mem
# ANCHOR_END: six_nd

rows, xs, ys = [], [], []
for name, spec in SIZES:
    n_tot, n_non, sec, tok_s, tf, mfu, pmem = bench_size(spec)
    xs.append(n_non / 1e6)
    ys.append(tf)
    rows.append([
        f"{name} (d={spec['d']})",
        fmt_count(n_tot),
        fmt_count(n_non),
        f"{sec * 1000:.1f} ms",
        f"{tok_s / 1e3:.1f}K",
        f"{tf:.2f}",
        pct(mfu),
        fmt_bytes(pmem),
    ])

header = ["尺寸", "总参数", "非嵌入 N", "每步耗时", "token/s", "TFLOP/s", "MFU", "峰值显存"]
print(table(header, rows))

rec = Rec(__file__)
rec.curve(
    "throughput",
    "四个尺寸的实测算力（TFLOP/s vs 非嵌入参数量）",
    [{"name": "实测 6ND 算力", "x": xs, "y": ys}],
    x={"label": "非嵌入参数量 N（M）", "log": True},
    y={"label": "实测算力（TFLOP/s）", "min": 0,
       "ref": [{"y": round(peak_tflops, 1), "label": f"bf16 峰值 {peak_tflops:.1f} TFLOP/s"}]},
    note=f"批 {BATCH}×{CTX}，bf16 autocast，各计 {STEPS} 步（本机一次运行）",
)
rec.table(
    "mfu",
    "四个尺寸的 6ND 算力与 MFU 实测",
    header,
    rows,
    align=["l", "r", "r", "r", "r", "r", "r", "r"],
    note=f"以 4096×4096 bf16 实测 {peak_tflops:.1f} TFLOP/s 为分母；N 不含嵌入（本机一次运行）",
)
rec.save()
