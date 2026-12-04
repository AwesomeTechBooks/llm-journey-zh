# needs: ch30/30_3_activation_outlier
"""30.4 fp8 和 int8：同样 8 位，在激活离群值和均匀分布上的误差对比。

读取 30_3 保存的第 26 层 down_proj 输入激活张量（ckpt/ch30/act.pt），
数值模拟 int8 per-tensor/per-channel 与 fp8 e4m3/e5m2 per-tensor（及无缩放 e4m3），
并与同形状的均匀分布 [-1, 1] 张量对照。
"""
import torch

from common.fmt import pct, table
from common.paths import ckpt
from common.rec import Rec
from common.train import device, seed_all
from quant import quant_metrics, quantize_fp8, quantize_sym

seed_all(30)
dev = device()

saved = torch.load(ckpt("ch30/act.pt"), map_location=dev, weights_only=True)
layer_id = saved["layer"]
act = saved["act"].float()                                    # [N_tokens, 3072]
unif = torch.empty_like(act).uniform_(-1.0, 1.0)              # 同样形状的均匀分布对照


def run_all(x):
    """对同一个张量跑 5 种 8 位量化模拟（数值模拟，不测 kernel 速度）。"""
    out = {}
    configs = [
        ("int8 per-tensor",     lambda t: (quantize_sym(t, 8, "tensor"), 0.0)),
        ("int8 per-channel",    lambda t: (quantize_sym(t, 8, "channel", axis=0), 0.0)),
        ("fp8 e4m3 per-tensor", lambda t: quantize_fp8(t, torch.float8_e4m3fn, scaled=True)),
        ("fp8 e5m2 per-tensor", lambda t: quantize_fp8(t, torch.float8_e5m2, scaled=True)),
        ("fp8 e4m3 无缩放",     lambda t: quantize_fp8(t, torch.float8_e4m3fn, scaled=False)),
    ]
    for name, fn in configs:
        xh, sat = fn(x)
        m = quant_metrics(x, xh, sat)
        mask = x.abs() > 1e-2
        rel = ((x[mask] - xh[mask]).abs() / x[mask].abs())
        m["med_rel"] = rel.median().item()
        m["rel_vec"] = rel
        out[name] = m
    return out


act_res = run_all(act)
unif_res = run_all(unif)
NAMES = list(act_res.keys())

act_n = act.numel()
act_kept = int((act.abs() > 1e-2).sum().item())
print(f"第 {layer_id} 层 down_proj 输入激活（形状 {list(act.shape)}，共 {act_n} 个元素，最大 {act.abs().max().item():.1f}，中位 {act.abs().median().item():.3f}）：")
print(f"注：中位相对误差与直方图仅统计 |x| > 0.01 的 {act_kept} 个元素（占 {pct(act_kept / act_n, 1)}），其余指标为全张量口径。")
a_rows = []
for name in NAMES:
    m = act_res[name]
    a_rows.append([name, pct(m["rel_l2"], 2), pct(m["med_rel"], 2), f"{m['max_err']:.2f}",
                   pct(m["zero_frac"], 2), pct(m["sat_frac"], 3)])
print(table(["格式与粒度", "相对 L2 误差", "中位相对误差", "最大误差", "归零比例", "饱和比例"],
            a_rows, align=["l", "r", "r", "r", "r", "r"]))

print("\n同形状均匀分布 Uniform(-1, 1) 对照（中位相对误差同样仅统计 |x| > 0.01）：")
u_rows = []
for name in NAMES:
    m = unif_res[name]
    u_rows.append([name, pct(m["rel_l2"], 2), pct(m["med_rel"], 2), f"{m['max_err']:.4f}", pct(m["sat_frac"], 3)])
print(table(["格式与粒度", "相对 L2 误差", "中位相对误差", "最大误差", "饱和比例"],
            u_rows, align=["l", "r", "r", "r", "r"]))

# 录制：fp8_bar（bar）与 fp8（hist）
rec = Rec(__file__)
rec.bar("fp8_bar", "8 位格式在真实激活与均匀分布上的相对 L2 误差",
        NAMES,
        [{"name": f"第 {layer_id} 层激活", "values": [act_res[n]["rel_l2"] for n in NAMES]},
         {"name": "均匀分布 [-1, 1]", "values": [unif_res[n]["rel_l2"] for n in NAMES]}],
        y={"label": "相对 L2 误差", "percent": True, "min": 0},
        note="数值模拟，不是硬件 fp8 kernel 实测；激活取自 30_3 保存的 Qwen3-0.6B 第 26 层")

bins = 40
edges = torch.linspace(0.0, 1.0, bins + 1).tolist()
hist_names = ["int8 per-tensor", "fp8 e4m3 per-tensor", "fp8 e5m2 per-tensor", "int8 per-channel"]
h_series = []
for name in hist_names:
    counts = torch.histc(act_res[name]["rel_vec"].clamp(0.0, 1.0), bins=bins, min=0.0, max=1.0).long().cpu().tolist()
    h_series.append({"name": name, "counts": counts})
rec.hist("fp8", f"第 {layer_id} 层激活相对误差分布（|x|>0.01）",
         edges, h_series,
         x={"label": "逐元素相对误差 |x − x̂| / |x|（仅 |x|>0.01，截在 1.0）"},
         y={"label": "元素个数", "log": True},
         note=f"仅统计 |x|>0.01 的 {act_kept} 个元素（共 {act_n} 个）；1.0 处尖峰为被压成 0 的元素；纵轴对数刻度")
rec.save()
