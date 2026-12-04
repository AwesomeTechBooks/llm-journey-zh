# timeout: 120
"""正弦位置编码：一张 48×64 的表，没有训练参数。

位置 p、维度对 i 的编码是 sin(p / 10000^(2i/d)) 和 cos(...)；
不同维度是波长不同的正弦波，相对位移 Δ 的相似度和起点无关。
"""
import math

import torch
import torch.nn.functional as F

from common.fmt import table
from common.gpt import sinusoid
from common.rec import Rec

T, D = 48, 64
pe = sinusoid(T, D)
print(f"编码矩阵 {tuple(pe.shape)}：{T} 个位置 × {D} 维，训练参数 0 个")
lam_max = 2 * math.pi * 10000 ** ((D - 2) / D)
print(f"最短波长 2π ≈ {2 * math.pi:.2f}，最长 2π·10000^((d-2)/d) ≈ {lam_max:.1f}")

rows = [[p] + [pe[p, j].item() for j in range(4)] for p in (0, 1, 2, 10, 24, 47)]
print("\n前 4 维（偶数维是 sin，奇数维是 cos）")
print(table(["位置"] + [f"维 {j}" for j in range(4)], rows, digits=3))

sims, spread = [], 0.0
for delta in range(1, 33):
    cos = F.cosine_similarity(pe[:T - delta], pe[delta:], dim=-1)
    sims.append(float(cos.mean()))
    spread = max(spread, float((cos - cos.mean()).abs().max()))

print(f"\n同一位移下，不同起点的余弦相似度最大差 {spread:.2e}")
print(table(["位移 Δ", "余弦相似度"], [[d, f"{sims[d - 1]:.4f}"] for d in (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)]))

rec = Rec(__file__)
rec.heat("pe", "正弦位置编码（48 个位置 × 64 维）",
         [{"name": f"{T}×{D}", "rows": [str(i) for i in range(T)], "cols": [str(j) for j in range(D)],
           "values": pe.tolist()}],
         row_label="位置", col_label="维度", range=[-1, 1], diverging=True,
         note=f"sin / cos 交替，波长 2π 到 {lam_max:.0f}；没有训练参数")
rec.curve("sim", "位置编码的相似度随相对位移变化",
          [{"name": "余弦相似度", "x": list(range(1, 33)), "y": sims}],
          x={"label": "相对位移 Δ（字）"}, y={"label": "余弦相似度", "min": 0.4, "max": 1.0},
          note="同一 Δ 下对所有起点取平均；不同起点的差小于 1e-6")
rec.save()
