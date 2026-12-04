"""三种 SDPA 后端（math、memory-efficient、flash）在单层注意力和 Qwen3-0.6B 上的耗时与显存。"""
import statistics
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from common.fmt import table
from common.hf import load as hf_load
from common.poems import load_poems
from common.rec import Rec
from common.train import device, seed_all

seed_all(0)
dev = device()
DTYPE = torch.bfloat16
SEQS = [512, 1024, 2048, 4096, 8192]
B, H, HD = 1, 4, 128

BACKENDS = [
    ("math", "math", SDPBackend.MATH),
    ("efficient", "memory-efficient", SDPBackend.EFFICIENT_ATTENTION),
    ("flash", "flash", SDPBackend.FLASH_ATTENTION),
]


def probe_backends():
    """探测本机 GPU 上哪些 SDPA 后端可以运行（bf16、causal）。"""
    q = torch.randn(1, H, 256, HD, device=dev, dtype=DTYPE)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    ok = []
    for key, label, backend in BACKENDS:
        try:
            with torch.no_grad(), sdpa_kernel(backend):
                F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cuda.synchronize()
            ok.append((key, label, backend))
        except RuntimeError as e:
            print(f"后端 {label} 不可用：{str(e).splitlines()[0][:80]}")
    del q, k, v
    torch.cuda.empty_cache()
    return ok


# ANCHOR: bench_sdpa
@torch.no_grad()
def bench_layer(backend, q, k, v, warmup=5, reps=20):
    """测单层 causal SDPA 的中位耗时（ms）和额外峰值显存（MB）。q/k/v: [B, H, T, hd]。"""
    for _ in range(warmup):
        with sdpa_kernel(backend):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        del out
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with sdpa_kernel(backend):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        del out
    return statistics.median(times), (torch.cuda.max_memory_allocated() - base) / (1024 ** 2)
# ANCHOR_END: bench_sdpa


def make_prompt_ids(tok, length):
    ids = []
    for p in load_poems("test"):
        ids.extend(tok(p["text"] + "\n", add_special_tokens=False)["input_ids"])
        if len(ids) >= length:
            break
    while len(ids) < length:
        ids.extend(ids)
    return torch.tensor([ids[:length]], dtype=torch.long, device=dev)


@torch.no_grad()
def bench_qwen_prefill(model, input_ids, backend, warmup=2, reps=5):
    """在 Qwen3-0.6B 全模型 prefill 上测某 SDPA 后端的中位耗时和峰值额外显存。"""
    for _ in range(warmup):
        with sdpa_kernel(backend):
            out = model(input_ids, use_cache=False, logits_to_keep=1)
        del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with sdpa_kernel(backend):
            out = model(input_ids, use_cache=False, logits_to_keep=1)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        del out
    extra_mb = (torch.cuda.max_memory_allocated() - base) / (1024 ** 2)
    torch.cuda.empty_cache()
    return statistics.median(times), extra_mb


avail = probe_backends()
print("可用 SDPA 后端：" + "、".join(label for _, label, _ in avail))

# 1. 数值等价性检查（T=1024）
q0 = torch.randn(B, H, 1024, HD, device=dev, dtype=DTYPE)
k0, v0 = torch.randn_like(q0), torch.randn_like(q0)
outs = {}
with torch.no_grad():
    for key, label, backend in avail:
        with sdpa_kernel(backend):
            outs[key] = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True)
if "math" in outs:
    diffs = []
    for key, label, _ in avail:
        if key != "math":
            d = float((outs[key] - outs["math"]).abs().max())
            diffs.append(f"{label} vs math 最大差 {d:.4f}")
    print("精确性检查（T=1024，bf16）：" + "；".join(diffs))
del q0, k0, v0, outs
torch.cuda.empty_cache()

# 2. 单层注意力（B=1, H=4, hd=128）扫长度
time_res = {key: [] for key, _, _ in avail}
mem_res = {key: [] for key, _, _ in avail}
rows = []
for seq_len in SEQS:
    reps = 20 if seq_len <= 4096 else 10
    q = torch.randn(B, H, seq_len, HD, device=dev, dtype=DTYPE)
    k, v = torch.randn_like(q), torch.randn_like(q)
    row = [seq_len]
    for key, label, backend in avail:
        torch.cuda.empty_cache()
        ms, mb = bench_layer(backend, q, k, v, reps=reps)
        time_res[key].append(ms)
        mem_res[key].append(mb)
        row.extend([f"{ms:.2f}", f"{mb:.1f}"])
    del q, k, v
    torch.cuda.empty_cache()
    rows.append(row)

header = ["序列长度"]
for _, label, _ in avail:
    header.extend([f"{label} (ms)", f"{label} (MB)"])
print(f"\n单层因果注意力（B={B}, H={H}, hd={HD}, bf16）：")
print(table(header, rows))

# 3. Qwen3-0.6B 全模型 prefill（T=2048, 4096）
tok, model = hf_load("Qwen3-0.6B", dtype=DTYPE, device=dev, attn_implementation="sdpa")
qwen_rows = []
for seq_len in (2048, 4096):
    ids = make_prompt_ids(tok, seq_len)
    row = [seq_len]
    for key, label, backend in avail:
        try:
            ms, mb = bench_qwen_prefill(model, ids, backend)
            row.extend([f"{ms:.1f}", f"{mb:.1f}"])
        except RuntimeError as e:
            row.extend(["失败", "-"])
    qwen_rows.append(row)
    del ids
    torch.cuda.empty_cache()

print("\nQwen3-0.6B 全模型 prefill（batch 1, bf16, use_cache=False）：")
print(table(header, qwen_rows))

# 录制实测图
rec = Rec(__file__)
rec.curve(
    "sdpa_time",
    "单层注意力耗时随序列长度的变化",
    [{"name": label, "x": SEQS, "y": time_res[key]} for key, label, _ in avail],
    x={"label": "序列长度 T", "log": True},
    y={"label": "耗时（ms）", "log": True},
    note="本机一次运行，B=1、4 头、head_dim=128、bf16 因果注意力",
)
rec.bar(
    "sdpa_mem",
    "单层注意力额外峰值显存随序列长度的变化",
    [f"T={s}" for s in SEQS],
    [{"name": label, "values": [round(mb, 1) for mb in mem_res[key]]} for key, label, _ in avail],
    y={"label": "额外峰值显存（MB）", "log": True},
    note="本机一次运行，纵轴对数刻度，不含输入 Q/K/V 本身，bf16 因果注意力",
)
rec.save()
