# timeout: 300
"""本机环境：显卡、显存、bf16 矩阵乘，以及 Qwen3-0.6B 的加载时间和显存。"""
import time

import torch

from common.fmt import table
from common.hf import load
from common.rec import Rec

assert torch.cuda.is_available(), "这个示例要一块 GPU"
dev = "cuda"
prop = torch.cuda.get_device_properties(0)
name = torch.cuda.get_device_name(0)
mem = prop.total_memory / 2**30

# 4096×4096 的 bf16 矩阵乘：先热三次，再取十次的平均。只说明这块卡做矩阵乘有多快，
# 和后面端到端训练的速度不是一回事。
N = 4096
a = torch.randn(N, N, device=dev, dtype=torch.bfloat16)
b = torch.randn(N, N, device=dev, dtype=torch.bfloat16)
for _ in range(3):
    a @ b
torch.cuda.synchronize()
reps = 10
t0 = time.perf_counter()
for _ in range(reps):
    a @ b
torch.cuda.synchronize()
sec = (time.perf_counter() - t0) / reps
tflops = 2 * N**3 / sec / 1e12
del a, b
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# 真实模型：分词器和 bf16 权重一起加载。峰值显存从这次重置之后算起。
t0 = time.perf_counter()
tok, model = load("Qwen3-0.6B")
load_s = time.perf_counter() - t0
peak = torch.cuda.max_memory_allocated() / 2**30

rows = [
    ["GPU", name],
    ["显存", f"{mem:.2f} GiB"],
    ["bf16 4096×4096 矩阵乘", f"{tflops:.1f} TFLOPS"],
    ["Qwen3-0.6B 加载（含分词器）", f"{load_s:.2f} 秒"],
    ["Qwen3-0.6B 峰值显存", f"{peak:.2f} GiB"],
]
print(table(["项目", "数值"], rows))

rec = Rec(__file__)
rec.table("env", "实测 0-1 本机环境和 Qwen3-0.6B 的加载", ["项目", "数值"], rows, align=["l", "r"],
          note="GPU 名称和显存来自 torch；TFLOPS 是 4096 矩阵乘十次的平均；加载时间本机一次运行")
rec.save()
