"""线性注意力的并行／循环数值等价，以及前向耗时与显存随上下文长度的变化。

1. 在 [2, 4, 64, 32] 随机张量上验证：因果并行、因果循环、分块因果三者数值等价；
   反例：去掉分母 z_t 后输出尺度随位置漂移，与并行形式对不上。
2. 测 T=128..4096 的前向耗时与峰值显存：标准 softmax 注意力（显式 QK^T）对分块线性注意力。
"""
import math
import statistics
import time

import torch

from common.fmt import table
from common.rec import Rec
from common.train import device, seed_all
from linear_gpt import linear_attn_chunked, linear_attn_parallel, linear_attn_recurrent


def full_attn_eager(q, k, v):
    """显式计算 (QK^T)V 的因果 softmax 注意力（物化 T×T 权重矩阵）。"""
    T, hd = q.shape[2], q.shape[3]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    att = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
    return att @ v


@torch.no_grad()
def bench(fn, q, k, v, warmup=3, reps=10):
    dev = q.device
    for _ in range(warmup):
        _ = fn(q, k, v)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        y = fn(q, k, v)
        torch.cuda.synchronize()
        mem_mb = (torch.cuda.max_memory_allocated() - base) / (1024 ** 2)
        del y
    else:
        mem_mb = 0.0
    times = []
    for _ in range(reps):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = fn(q, k, v)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), mem_mb


seed_all(0)
dev = device()

# 1. 数值等价验证 + 去掉分母 z_t 的反例
q = torch.randn(2, 4, 64, 32, device=dev)
k = torch.randn(2, 4, 64, 32, device=dev)
v = torch.randn(2, 4, 64, 32, device=dev)

with torch.no_grad():
    y_par = linear_attn_parallel(q, k, v)
    y_rec = linear_attn_recurrent(q, k, v, normalize=True)
    y_chk = linear_attn_chunked(q, k, v, chunk_size=16)
    y_noz = linear_attn_recurrent(q, k, v, normalize=False)

diff_rows = [
    ["因果并行（基准）", "0", f"{y_par[:, :, 0].norm(dim=-1).mean():.2f}", f"{y_par[:, :, -1].norm(dim=-1).mean():.2f}"],
    ["因果循环（带 zₜ）", f"{(y_rec - y_par).abs().max():.2e}", f"{y_rec[:, :, 0].norm(dim=-1).mean():.2f}", f"{y_rec[:, :, -1].norm(dim=-1).mean():.2f}"],
    ["分块因果（C=16）", f"{(y_chk - y_par).abs().max():.2e}", f"{y_chk[:, :, 0].norm(dim=-1).mean():.2f}", f"{y_chk[:, :, -1].norm(dim=-1).mean():.2f}"],
    ["循环去分母（无 zₜ）", f"{(y_noz - y_par).abs().max():.2f}", f"{y_noz[:, :, 0].norm(dim=-1).mean():.2f}", f"{y_noz[:, :, -1].norm(dim=-1).mean():.2f}"],
]
print("形状 [2, 4, 64, 32] 数值等价与去分母反例（fp32）：")
print(table(["实现方式", "对并行最大差", "t=0 范数", "t=63 范数"], diff_rows, align=["l", "r", "r", "r"]))

# 2. 耗时与显存随上下文长度 T（bf16，B=2，H=8，hd=64）
LENGTHS = [128, 256, 512, 1024, 2048, 4096]
B, H, HD = 2, 8, 64
full_ms, lin_ms, full_mb, lin_mb = [], [], [], []
cost_rows = []
for T in LENGTHS:
    qb = torch.randn(B, H, T, HD, device=dev, dtype=torch.bfloat16)
    kb = torch.randn(B, H, T, HD, device=dev, dtype=torch.bfloat16)
    vb = torch.randn(B, H, T, HD, device=dev, dtype=torch.bfloat16)
    ft, fm = bench(full_attn_eager, qb, kb, vb)
    lt, lm = bench(lambda a, b, c: linear_attn_chunked(a, b, c, chunk_size=64), qb, kb, vb)
    full_ms.append(ft); lin_ms.append(lt)
    full_mb.append(fm); lin_mb.append(lm)
    cost_rows.append([T, f"{ft:.2f}", f"{lt:.2f}", f"{fm:.1f}", f"{lm:.1f}"])
    del qb, kb, vb

print(f"\n前向耗时与峰值显存（bf16，B={B}、H={H}、hd={HD}，10 次中位数）：")
print(table(["T", "全注意力(ms)", "线性分块(ms)", "全注意力(MB)", "线性分块(MB)"], cost_rows, align=["r"] * 5))

rec = Rec(__file__)
rec.table("diff", "并行、循环、分块等价性与去分母反例",
          ["实现方式", "对并行最大差", "t=0 范数", "t=63 范数"],
          diff_rows, align=["l", "r", "r", "r"],
          note="随机 q、k、v，形状 [2, 4, 64, 32]，fp32")
rec.curve("time", "前向耗时随序列长度的变化（双对数）",
          [{"name": "全注意力", "x": LENGTHS, "y": full_ms},
           {"name": "线性分块", "x": LENGTHS, "y": lin_ms}],
          x={"label": "序列长度 T", "log": True},
          y={"label": "前向耗时（ms）", "log": True},
          note="本机一次运行，bf16，B=2、H=8、hd=64，10 次中位数；线性分块 C=64")
rec.curve("mem", "前向峰值显存随序列长度的变化（双对数）",
          [{"name": "全注意力", "x": LENGTHS, "y": full_mb},
           {"name": "线性分块", "x": LENGTHS, "y": lin_mb}],
          x={"label": "序列长度 T", "log": True},
          y={"label": "峰值新增显存（MB）", "log": True},
          note="本机一次运行，bf16，B=2、H=8、hd=64；全注意力显式物化 T×T，线性分块 C=64")
rec.save()
