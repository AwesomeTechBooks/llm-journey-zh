"""A.2 softmax 和数值稳定：朴素 exp 与减最大值的对比，以及温度缩放。"""
import math

import torch
import torch.nn.functional as F

from common.fmt import table
from common.rec import Rec


# ANCHOR: softmax
def softmax_naive(z):
    e = torch.exp(z)                          # logits 很大时上溢成 inf
    return e / e.sum(dim=-1, keepdim=True)


def softmax_stable(z, temperature=1.0):
    z = z / temperature                       # 温度缩放
    shifted = z - z.max(dim=-1, keepdim=True).values
    e = torch.exp(shifted)                    # 最大指数是 exp(0) = 1
    return e / e.sum(dim=-1, keepdim=True)
# ANCHOR_END: softmax


def fmt_vec(t):
    parts = []
    for v in t.tolist():
        if math.isnan(v):
            parts.append("nan")
        elif math.isinf(v):
            parts.append("inf")
        else:
            parts.append(f"{v:.4f}")
    return "[" + ", ".join(parts) + "]"


def status_of(z, p):
    if torch.isfinite(p).all():
        return "正常"
    raw_e = torch.exp(z)
    if torch.isinf(raw_e).any():
        return "exp 上溢→nan"
    if raw_e.sum().item() == 0.0:
        return "exp 下溢→0/0"
    return "异常"


cases = [
    ("[1, 2, 3]", [1.0, 2.0, 3.0]),
    ("[1000, 1001, 1002]", [1000.0, 1001.0, 1002.0]),
    ("[-1000, -999, -998]", [-1000.0, -999.0, -998.0]),
]

rows = []
max_ref_diff = 0.0
for label, vals in cases:
    z = torch.tensor(vals, dtype=torch.float32)
    p_naive = softmax_naive(z)
    p_stable = softmax_stable(z)
    p_torch = F.softmax(z, dim=-1)
    max_ref_diff = max(max_ref_diff, (p_stable - p_torch).abs().max().item())

    for impl, p in [("朴素 exp", p_naive), ("减最大值", p_stable)]:
        s = p.sum().item()
        s_txt = "nan" if math.isnan(s) else f"{s:.4f}"
        rows.append([label, impl, fmt_vec(p), s_txt, status_of(z, p)])

cols = ["输入 logits", "实现", "输出概率", "概率和", "状态"]
align = ["l", "l", "l", "r", "l"]
print(table(cols, rows, align=align))
print(f"减最大值版与 F.softmax 最大绝对误差：{max_ref_diff:.2e}")

# 温度缩放：对同一组 logits = [1, 2, 3] 除以不同温度 T
base = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
temps = [0.5, 1.0, 2.0]
temp_series = []
temp_rows = []
for t in temps:
    p = softmax_stable(base, temperature=t)
    temp_series.append({"name": f"T = {t:g}", "values": p.tolist()})
    temp_rows.append([f"T = {t:g}"] + [f"{v:.4f}" for v in p.tolist()])

print()
print("温度缩放（logits = [1, 2, 3]）：")
print(table(["温度", "z0=1", "z1=2", "z2=3"], temp_rows, align=["l", "r", "r", "r"]))

rec = Rec(__file__)
rec.table("softmax", "朴素 softmax 与减最大值的数值对比（float32）", cols, rows, align=align,
          note="三组输入相邻元素的差都是 1，数学上对应完全相同的概率分布")
rec.bar("probs", "不同温度下的 softmax 概率分布",
        categories=["z₀ = 1", "z₁ = 2", "z₂ = 3"],
        series=temp_series,
        y={"label": "概率", "unit": "%", "percent": True, "min": 0},
        note="输入 logits = [1, 2, 3]，按 softmax(z / T) 计算")
rec.save()
