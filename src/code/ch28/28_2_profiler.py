"""用 torch.profiler 分解单步 decode：CUDA kernel 数、GPU 核函数时间与空等比例。"""
import gc
import time

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from bench import _get_cache, make_prompt_ids
from common.fmt import pct, table
from common.hf import load
from common.rec import Rec
from common.train import device, seed_all

PROMPT_LEN = 128
WARMUP = 5
WALL_STEPS = 10
PROF_STEPS = 5

seed_all(0)
dev = device()


@torch.no_grad()
def profile_decode(model, ids, warmup=WARMUP, wall_steps=WALL_STEPS, prof_steps=PROF_STEPS):
    """统计单步 decode 的无剖析墙钟时间、CUDA kernel 数与 GPU 核函数合计时间。"""
    out = model(ids, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    past = _get_cache(out)
    for _ in range(warmup):
        out = model(nxt, cache=past, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        past = _get_cache(out)

    # ANCHOR: profile_decode
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(wall_steps):                     # 关闭 profiler 单测墙钟，避开回调开销
        out = model(nxt, cache=past, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        past = _get_cache(out)
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000 / wall_steps

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(prof_steps):
            out = model(nxt, cache=past, use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            past = _get_cache(out)
        torch.cuda.synchronize()
    cuda_evts = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    gpu_ms = sum(e.time_range.end - e.time_range.start for e in cuda_evts) / 1000 / prof_steps
    # ANCHOR_END: profile_decode

    kernels = len(cuda_evts) / prof_steps
    idle_ms = max(0.0, wall_ms - gpu_ms)
    del past, out, nxt
    torch.cuda.empty_cache()
    return {
        "kernels": kernels,
        "gpu_ms": gpu_ms,
        "wall_ms": wall_ms,
        "idle_ms": idle_ms,
        "idle_ratio": idle_ms / wall_ms,
    }


plan = [
    ("Qwen3-0.6B", [1, 8, 32]),
    ("Qwen3-1.7B", [1]),
]

rows, res = [], []
for name, batches in plan:
    tok, model = load(name, dtype=torch.bfloat16, device=dev)
    short = name.replace("Qwen3-", "")
    for b in batches:
        ids = make_prompt_ids(tok, PROMPT_LEN, batch=b, device=dev)
        r = profile_decode(model, ids)
        del ids
        torch.cuda.empty_cache()

        label = f"{short} b={b}"
        res.append({"label": label, **r})
        rows.append([
            label,
            f"{r['kernels']:.0f}",
            f"{r['gpu_ms']:.2f}",
            f"{r['wall_ms']:.2f}",
            f"{r['idle_ms']:.2f}",
            pct(r["idle_ratio"]),
        ])
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

print(f"单步 decode 剖析（bf16，提示 {PROMPT_LEN} token；墙钟为无剖析 {WALL_STEPS} 步平均，kernel 为 {PROF_STEPS} 步平均）：")
print(table(
    ["配置", "CUDA kernel 数", "GPU 核函数(ms)", "墙钟(ms)", "GPU 空等(ms)", "空等占比"],
    rows,
    align=["l", "r", "r", "r", "r", "r"],
))

rec = Rec(__file__)
rec.bar(
    "breakdown",
    "单步 decode 的墙钟时间与 GPU 核函数时间",
    [r["label"] for r in res],
    [
        {"name": "墙钟耗时", "values": [r["wall_ms"] for r in res]},
        {"name": "GPU 核函数合计", "values": [r["gpu_ms"] for r in res]},
    ],
    y={"label": "单步耗时（ms）", "min": 0},
    note="提示 128 token；墙钟无剖析测得，GPU 核函数由 torch.profiler 测得，差值为空等",
)
rec.save()
