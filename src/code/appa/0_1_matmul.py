"""A.1 矩阵乘和形状：手算 2×3 乘 3×2、批矩阵乘与 4096 方阵耗时。"""
import torch

from common.fmt import table
from common.rec import Rec
from common.train import Timer, seed_all

seed_all(0)


# ANCHOR: matmul
def matmul_hand(A, B):
    m, k = len(A), len(A[0])          # A: [m, k]
    n = len(B[0])                     # B: [k, n]
    assert k == len(B), f"内维不等：{k} != {len(B)}"
    return [[sum(A[i][p] * B[p][j] for p in range(k))
             for j in range(n)] for i in range(m)]
# ANCHOR_END: matmul


def fmt_diff(v):
    return "0" if v == 0.0 else f"{v:.2e}"


# 1. 手算 [2, 3] @ [3, 2]，和 PyTorch 核对
A = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
B = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
C_hand = matmul_hand(A, B)
C_torch = torch.tensor(A) @ torch.tensor(B)
diff_small = (torch.tensor(C_hand) - C_torch).abs().max().item()
print(f"手算 [2, 3] @ [3, 2] = {[[int(x) for x in r] for r in C_hand]}")

# 2. 线性层广播：[B, T, d] @ [d, d] -> [B, T, d]
B_sz, T_len, d = 4, 8, 16
X = torch.randn(B_sz, T_len, d)       # [B, T, d]
W = torch.randn(d, d)                 # [d, d]
Y = X @ W                             # [B, T, d]
Y_loop = torch.stack([torch.stack([X[b, t] @ W for t in range(T_len)]) for b in range(B_sz)])
diff_lin = (Y - Y_loop).abs().max().item()

# 3. 批矩阵乘（如注意力打分 Q @ K^T）：[B, T, d] @ [B, d, T] -> [B, T, T]
Q = torch.randn(B_sz, T_len, d)       # [B, T, d]
K = torch.randn(B_sz, T_len, d)       # [B, T, d]
S = Q @ K.transpose(-1, -2)           # [B, T, T]
S_loop = torch.stack([Q[b] @ K[b].T for b in range(B_sz)])
diff_bmm = (S - S_loop).abs().max().item()

# 4. 内维不等时直接报错
try:
    _ = torch.randn(2, 3) @ torch.randn(2, 3)
except RuntimeError as e:
    print(f"内维不等示例 [2, 3] @ [2, 3] 报错：{e}")

# 5. 4096×4096 矩阵乘计时（CPU fp32 与 GPU fp32 / bf16）
N = 4096
rows = [
    ["手算 2×3 乘 3×2", "[2, 3]", "[3, 2]", "[2, 2]", fmt_diff(diff_small), "—"],
    ["线性层 X @ W", "[4, 8, 16]", "[16, 16]", "[4, 8, 16]", fmt_diff(diff_lin), "—"],
    ["批矩阵乘 Q @ K^T", "[4, 8, 16]", "[4, 16, 8]", "[4, 8, 8]", fmt_diff(diff_bmm), "—"],
]


def bench_matmul(dev, dtype, warmup, runs):
    m1 = torch.randn(N, N, device=dev, dtype=dtype)
    m2 = torch.randn(N, N, device=dev, dtype=dtype)
    for _ in range(warmup):
        _ = m1 @ m2
    with Timer() as t:
        for _ in range(runs):
            _ = m1 @ m2
    return (t.seconds / runs) * 1000.0


cpu_ms = bench_matmul("cpu", torch.float32, warmup=1, runs=3)
rows.append(["4096 方阵 (CPU fp32)", "[4096, 4096]", "[4096, 4096]", "[4096, 4096]", "—", f"{cpu_ms:.4g}"])

if torch.cuda.is_available():
    gpu_fp32_ms = bench_matmul("cuda", torch.float32, warmup=3, runs=20)
    gpu_bf16_ms = bench_matmul("cuda", torch.bfloat16, warmup=3, runs=20)
    rows.append(["4096 方阵 (GPU fp32)", "[4096, 4096]", "[4096, 4096]", "[4096, 4096]", "—", f"{gpu_fp32_ms:.4g}"])
    rows.append(["4096 方阵 (GPU bf16)", "[4096, 4096]", "[4096, 4096]", "[4096, 4096]", "—", f"{gpu_bf16_ms:.4g}"])

cols = ["运算", "左形状", "右形状", "结果形状", "最大差", "耗时 (ms)"]
align = ["l", "l", "l", "l", "r", "r"]
print(table(cols, rows, align=align))

rec = Rec(__file__)
rec.table("shapes", "矩阵乘形状、最大误差与 4096 方阵耗时", cols, rows, align=align,
          note="本机一次运行；4096 方阵为多次平均单次耗时（CPU 3 次，GPU 20 次）")
rec.save()
