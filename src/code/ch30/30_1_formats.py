"""30.1 数的格式：同样 16 位或 8 位，把位花在指数还是尾数上，误差差多少？

对两组实数（一组跨越 5 个数量级 1e-3..1e2，一组标准正态分布 N(0,1)），
分别计算 8 种格式舍入后的最近可表示值和中位相对误差。
"""
import math

import torch

from common.fmt import pct, table
from common.rec import Rec
from common.train import device, seed_all
from quant import quantize_nf4, quantize_sym

seed_all(30)
dev = device()

# 1. 两组测试实数（用 float64 当作“真值”）
n = 4000
exp_u = torch.empty(n, dtype=torch.float64, device=dev).uniform_(-3.0, 2.0)
signs = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0).to(torch.float64)
x_wide = signs * (10.0 ** exp_u)                              # 跨越 10^-3 到 10^2（5 个数量级）
x_norm = torch.randn(n, dtype=torch.float64, device=dev)      # 标准正态分布 N(0, 1)


def round_format(x64, name):
    """把 float64 真值转换到指定格式，再转回 float64。"""
    x32 = x64.float()
    if name == "fp32":
        return x32.double()
    if name == "bf16":
        return x32.to(torch.bfloat16).double()
    if name == "fp16":
        return x32.to(torch.float16).double()
    if name == "fp8 e4m3":
        fmax = torch.finfo(torch.float8_e4m3fn).max
        return x32.clamp(-fmax, fmax).to(torch.float8_e4m3fn).double()
    if name == "fp8 e5m2":
        fmax = torch.finfo(torch.float8_e5m2).max
        return x32.clamp(-fmax, fmax).to(torch.float8_e5m2).double()
    if name == "int8":
        return quantize_sym(x32, 8, "tensor").double()
    if name == "int4":
        return quantize_sym(x32, 4, "tensor").double()
    if name == "nf4":
        return quantize_nf4(x32).double()
    raise ValueError(name)


def med_rel_err(x64, x_hat):
    mask = x64.abs() > 1e-6
    return ((x64[mask] - x_hat[mask]).abs() / x64[mask].abs()).median().item()


def fmt_max(dt):
    v = torch.finfo(dt).max
    return f"{v:.0f}" if v < 1e6 else f"{v:.2e}"


SPECS = [
    ("fp32",     32, "1 / 8 / 23",  fmt_max(torch.float32)),
    ("bf16",     16, "1 / 8 / 7",   fmt_max(torch.bfloat16)),
    ("fp16",     16, "1 / 5 / 10",  fmt_max(torch.float16)),
    ("fp8 e4m3",  8, "1 / 4 / 3",   fmt_max(torch.float8_e4m3fn)),
    ("fp8 e5m2",  8, "1 / 5 / 2",   fmt_max(torch.float8_e5m2)),
    ("int8",      8, "均匀 255 格", "[-127, 127]×s"),
    ("int4",      4, "均匀 15 格",  "[-7, 7]×s"),
    ("nf4",       4, "正态 16 格",  "[-1, 1]×s"),
]

rows, rec_rows = [], []
wide_errs, norm_errs = {}, {}
for name, bits, layout, max_s in SPECS:
    ew = med_rel_err(x_wide, round_format(x_wide, name))
    en = med_rel_err(x_norm, round_format(x_norm, name))
    wide_errs[name], norm_errs[name] = ew, en
    ew_s = f"{ew:.2e}" if ew < 1e-4 else pct(ew, 2)
    en_s = f"{en:.2e}" if en < 1e-4 else pct(en, 2)
    rows.append([name, f"{bits} bit", layout, max_s, ew_s, en_s])
    rec_rows.append([name, f"{bits} bit", layout, max_s, ew_s, en_s])

header = ["格式", "位宽", "切分(S/E/M)", "最大可表示值", "宽范围中位误差", "正态中位误差"]
print("8 种数值格式的表示范围与中位相对误差（各 4000 个实数，统计 |x| > 1e-6）：")
print(table(header, rows, align=["l", "r", "l", "r", "r", "r"]))

# 2. 6 个跨越 5 个数量级的样点，看各格式舍入后的最近可表示值
probes = torch.tensor([0.001, 0.01, 0.1, 1.0, 10.0, 100.0], dtype=torch.float64, device=dev)
probe_fmts = ["fp16", "bf16", "fp8 e4m3", "fp8 e5m2", "int8"]
rounded = {f: round_format(probes, f).cpu().tolist() for f in probe_fmts}
p_rows = []
for i, v in enumerate(probes.cpu().tolist()):
    p_rows.append([f"{v:g}"] + [f"{rounded[f][i]:.5g}" for f in probe_fmts])
print("\n6 个具体实数舍入后的最近可表示值（int8 按最大 100 定 scale）：")
print(table(["真值"] + probe_fmts, p_rows, align=["r"] * (len(probe_fmts) + 1)))

rec = Rec(__file__)
rec.table("formats", "常见数值格式的位宽、范围与中位相对误差", header, rec_rows,
          align=["l", "r", "l", "r", "r", "r"],
          note="每组 4000 个数（|x|>1e-6）；宽范围 10⁻³–10²、正态 N(0,1)；fp32 写比值，其余写百分比")
bar_fmts = [s[0] for s in SPECS if s[0] != "fp32"]
rec.bar("error", "不同格式在宽范围与正态分布上的中位相对误差",
        bar_fmts,
        [{"name": "宽范围 10⁻³–10²", "values": [wide_errs[f] for f in bar_fmts]},
         {"name": "正态分布 N(0,1)", "values": [norm_errs[f] for f in bar_fmts]}],
        y={"label": "中位相对误差", "percent": True, "log": True},
        note="fp32 中位相对误差约 2e-8（2.02e-08 / 2.03e-08），未列入柱图；仅统计 |x|>1e-6；纵轴对数刻度")
rec.save()
