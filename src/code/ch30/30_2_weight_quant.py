"""30.2 权重量化：对称/非对称、per-tensor/per-channel/group=128 与截断误差。

取 Qwen3-0.6B 第 0、13、27 层的 q_proj、o_proj、down_proj（共 9 个权重矩阵），
测量不同位宽和粒度的 MSE、相对 L2 误差、最大误差和余弦相似度，并在第 0 层 q_proj 上测截断分位点。
"""
import os

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import torch
from transformers.utils import logging as hf_logging

from common.fmt import pct, table
from common.hf import load
from common.rec import Rec
from common.train import device, seed_all
from quant import quant_metrics, quantize_asym, quantize_sym

hf_logging.disable_progress_bar()
seed_all(30)
dev = device()

_, model = load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
LAYERS = [0, 13, 27]
PROJS = ("q_proj", "o_proj", "down_proj")

weights = []
for li in LAYERS:
    layer = model.model.layers[li]
    mods = {"q_proj": layer.self_attn.q_proj, "o_proj": layer.self_attn.o_proj, "down_proj": layer.mlp.down_proj}
    for pname in PROJS:
        weights.append((li, pname, mods[pname].weight.detach().float()))

CONFIGS = [
    ("int8 per-tensor",   8, "sym",  "tensor"),
    ("int8 per-channel",  8, "sym",  "channel"),
    ("int8 group=128",    8, "sym",  "group"),
    ("int4 per-tensor",   4, "sym",  "tensor"),
    ("int4 per-channel",  4, "sym",  "channel"),
    ("int4 group=128",    4, "sym",  "group"),
    ("int4 非对称 g=128", 4, "asym", "group"),
]

agg = {c[0]: {"mse": [], "rel_l2": [], "max_err": [], "cos": []} for c in CONFIGS}
l27_down_errs = {}

for li, pname, w in weights:
    for label, bits, kind, gran in CONFIGS:
        wh = quantize_sym(w, bits, gran, 128) if kind == "sym" else quantize_asym(w, bits, gran, 128)
        m = quant_metrics(w, wh)
        for k in agg[label]:
            agg[label][k].append(m[k])
        if li == 27 and pname == "down_proj" and label in ("int4 per-tensor", "int4 per-channel", "int4 group=128"):
            l27_down_errs[label] = (w - wh).reshape(-1)

# 1. 汇总 9 个抽样权重矩阵的平均误差
rows = []
for label, *_ in CONFIGS:
    d = agg[label]
    mse = sum(d["mse"]) / len(d["mse"])
    rel = sum(d["rel_l2"]) / len(d["rel_l2"])
    mx = sum(d["max_err"]) / len(d["max_err"])
    cos = sum(d["cos"]) / len(d["cos"])
    rows.append([label, f"{mse:.2e}", pct(rel, 2), f"{mx:.4f}", f"{cos:.6f}"])

print("Qwen3-0.6B 抽样 9 个权重矩阵（第 0/13/27 层的 q/o/down_proj）的平均量化误差：")
print(table(["方案", "平均 MSE", "相对 L2 误差", "平均最大误差", "余弦相似度"], rows, align=["l", "r", "r", "r", "r"]))

# 2. 弄坏它：第 27 层 down_proj（1024x3072）上 per-channel 改成 per-tensor
w27 = next(w for li, p, w in weights if li == 27 and p == "down_proj")
print("\n第 27 层 down_proj（1024×3072）的 int4 粒度对比：")
b_rows = []
for label, gran in [("int4 group=128", "group"), ("int4 per-channel", "channel"), ("int4 per-tensor", "tensor")]:
    m = quant_metrics(w27, quantize_sym(w27, 4, gran, 128))
    b_rows.append([label, f"{m['mse']:.2e}", pct(m["rel_l2"], 2), f"{m['max_err']:.4f}", f"{m['cos']:.6f}"])
print(table(["方案", "MSE", "相对 L2 误差", "最大误差", "余弦相似度"], b_rows, align=["l", "r", "r", "r", "r"]))

# 3. 舍入误差 vs 截断误差：第 0 层 q_proj int4 per-tensor 裁剪分位点
w0 = next(w for li, p, w in weights if li == 0 and p == "q_proj")
print("\n第 0 层 q_proj（int4 per-tensor）裁掉极端值后的误差权衡：")
c_rows = []
for q in (1.0, 0.999, 0.995, 0.99):
    clip = w0.abs().amax().item() if q == 1.0 else torch.quantile(w0.abs().reshape(-1), q).item()
    wh = quantize_sym(w0, 4, "tensor", clip_max=clip)
    sat = (w0.abs() > clip).float().mean().item()
    m = quant_metrics(w0, wh, sat)
    c_rows.append([f"{q * 100:.1f}%", f"{clip:.4f}", f"{m['mse']:.2e}", f"{m['max_err']:.4f}", pct(sat, 2)])
print(table(["范围分位", "截断阈值", "MSE", "最大误差", "饱和比例"], c_rows, align=["r", "r", "r", "r", "r"]))

# 录制：granularity（bar）与 weight_err（hist）
rec = Rec(__file__)
cats = ["per-tensor", "per-channel", "group=128"]
i8_vals = [sum(agg[f"int8 {c}"]["rel_l2"]) / len(weights) for c in cats]
i4_vals = [sum(agg[f"int4 {c}"]["rel_l2"]) / len(weights) for c in cats]
rec.bar("granularity", "不同位宽与量化粒度的平均相对 L2 误差",
        cats,
        [{"name": "int8 对称", "values": i8_vals},
         {"name": "int4 对称", "values": i4_vals}],
        y={"label": "相对 L2 误差", "percent": True, "min": 0},
        note="Qwen3-0.6B 第 0、13、27 层的 q_proj/o_proj/down_proj（共 9 个矩阵）均值")

lo, hi, bins = -0.06, 0.06, 48
edges = torch.linspace(lo, hi, bins + 1).tolist()
hist_series = []
for label in ("int4 per-tensor", "int4 per-channel", "int4 group=128"):
    counts = torch.histc(l27_down_errs[label].clamp(lo, hi), bins=bins, min=lo, max=hi).long().cpu().tolist()
    hist_series.append({"name": label, "counts": counts})
rec.hist("weight_err", "第 27 层 down_proj 的 int4 误差分布",
         edges, hist_series,
         x={"label": "量化误差 w − ŵ"},
         y={"label": "权重个数", "log": True},
         note="Qwen3-0.6B 第 27 层 down_proj（314.6 万权重），横轴截在 ±0.06，纵轴对数刻度")
rec.save()
