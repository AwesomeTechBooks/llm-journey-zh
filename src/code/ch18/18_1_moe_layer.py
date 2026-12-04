"""18.1 一个 MoE 层：稠密前馈 vs 8 专家 top-2 的参数、激活量、前馈乘加与每步耗时。"""
import torch
from torch.profiler import ProfilerActivity, profile

from common.fmt import pct, table
from common.gpt import build
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import Timer, device, fmt_count, lm_batches, seed_all
from moe import make_cfg, make_moe_cfg, param_and_mac_stats

WARMUP = 5
MEASURE = 30
BATCH = 64

v, dev = vocab(), device()
tokens = lm_tokens("train")
seed_all(0)
g = torch.Generator().manual_seed(0)
batches = [lm_batches(tokens, BATCH, 128, g, dev) for _ in range(WARMUP + MEASURE)]

dense_cfg = make_cfg(len(v))
moe_cfg = make_moe_cfg(len(v), experts=8, topk=2, mult=0.5, balance="aux")

seed_all(42)
dense = build(dense_cfg).to(dev)
seed_all(42)
moe = build(moe_cfg).to(dev)


def bench_step(model):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=dev == "cuda")
    for x, y in batches[:WARMUP]:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with Timer() as t:
        for x, y in batches[WARMUP:]:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                _, loss, _ = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    ms = 1000.0 * t.seconds / MEASURE
    # 单步 profiler：统计前向+反向里启动了多少次 CUDA 核函数（解释为何乘加少但更慢）
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev == "cuda" else [])
    x, y = batches[WARMUP]
    with profile(activities=acts) as prof:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
    if dev == "cuda":
        torch.cuda.synchronize()
    kernels = sum(e.count for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA)
    return ms, kernels


d_st = param_and_mac_stats(dense)
m_st = param_and_mac_stats(moe)
d_ms, d_kern = bench_step(dense)
m_ms, m_kern = bench_step(moe)

rows = [
    ["稠密 GPT", fmt_count(d_st["total"]), fmt_count(d_st["active"]),
     fmt_count(d_st["ff_total"]), fmt_count(d_st["ff_active"]),
     fmt_count(d_st["ff_macs"]), round(d_ms, 1), d_kern],
    ["MoE（8 选 2）", fmt_count(m_st["total"]), fmt_count(m_st["active"]),
     fmt_count(m_st["ff_total"]), fmt_count(m_st["ff_active"]),
     fmt_count(m_st["ff_macs"]), round(m_ms, 1), m_kern],
]
header = ["模型", "总参数", "激活参数", "前馈总参数", "前馈激活", "前馈乘加/字", "每步耗时(ms)", "单步核函数"]
print(f"批大小 {BATCH}×128，bf16，预热 {WARMUP} 步、计时 {MEASURE} 步（前向+反向+更新）")
print(table(header, rows, align=["l", "r", "r", "r", "r", "r", "r", "r"], digits=1))
print(
    f"MoE / 稠密：总参数 {pct(m_st['total'] / d_st['total'])}，"
    f"总激活 {pct(m_st['active'] / d_st['active'])}，"
    f"前馈激活 {pct(m_st['ff_active'] / d_st['ff_active'])}，"
    f"前馈乘加 {pct(m_st['ff_macs'] / d_st['ff_macs'])}，"
    f"每步耗时 {pct(m_ms / d_ms)}，"
    f"核函数数 {m_kern / max(1, d_kern):.1f} 倍"
)

rec = Rec(__file__)
rec.table("summary", "稠密模型与 MoE（8 专家 top-2）对照", header, rows,
          align=["l", "r", "r", "r", "r", "r", "r", "r"],
          note=f"本机一次运行，批 {BATCH}×128，6 层 d=384；MoE 每专家隐藏 192 维")
rec.bar(
    "cost",
    "MoE 相对稠密模型的比例（稠密 = 100%）",
    ["总参数", "总激活参数", "前馈乘加/字", "实测每步耗时"],
    [{"name": "MoE / 稠密", "values": [
        100.0 * m_st["total"] / d_st["total"],
        100.0 * m_st["active"] / d_st["active"],
        100.0 * m_st["ff_macs"] / d_st["ff_macs"],
        100.0 * m_ms / d_ms,
    ]}],
    y={"label": "相对稠密模型", "unit": "%", "min": 0},
    note="稠密模型为 100%；实测耗时含逐专家循环的分发与核函数启动开销",
)
rec.save()
