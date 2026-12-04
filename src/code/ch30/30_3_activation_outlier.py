"""30.3 激活的离群值：Qwen3-0.6B 跑 16 段唐诗，测每层 down_proj 输入的通道峰值。

把每层 3072 个通道的最大绝对值录成热力图和柱状图，并保存第 26 层的激活张量供 30_4 使用。
"""
import math
import os

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import torch
from transformers.utils import logging as hf_logging

from common.fmt import table
from common.hf import load
from common.paths import ckpt
from common.poems import load_poems, sample
from common.rec import Rec
from common.train import device, seed_all

hf_logging.disable_progress_bar()
seed_all(30)
dev = device()

tok, model = load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
n_layers = len(model.model.layers)
poems = sample(load_poems("test"), 16, seed=30)

SAVE_LAYER = 26
ch_max = [None] * n_layers
saved_chunks = []
hooks = []


def make_hook(li):
    def fn(mod, inp, out):
        x = inp[0].detach()                                   # [1, T, 3072]
        am = x.float().abs().amax(dim=(0, 1))                 # [3072]
        ch_max[li] = am if ch_max[li] is None else torch.maximum(ch_max[li], am)
        if li == SAVE_LAYER:
            saved_chunks.append(x.squeeze(0).to(torch.bfloat16).cpu())
    return fn


for i, layer in enumerate(model.model.layers):
    hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(i)))

total_tokens = 0
with torch.no_grad():
    for p in poems:
        ids = tok(p["text"], return_tensors="pt", truncation=True, max_length=128).input_ids.to(dev)
        total_tokens += ids.shape[1]
        model(ids)
for h in hooks:
    h.remove()

mat = torch.stack(ch_max, dim=0).cpu()                        # [28, 3072]
act_save = torch.cat(saved_chunks, dim=0)                     # [total_tokens, 3072]
torch.save({"layer": SAVE_LAYER, "act": act_save, "tokens": total_tokens}, ckpt("ch30/act.pt"))

# 1. 打印每层最大/中位数比和前 3 个离群通道
rows = []
for li in range(n_layers):
    v = mat[li]
    mx, med = v.max().item(), v.median().item()
    top = v.topk(3)
    top_s = ", ".join(f"{i}({val:.1f})" for i, val in zip(top.indices.tolist(), top.values.tolist()))
    rows.append([f"第 {li:2d} 层", f"{mx:.1f}", f"{med:.2f}", f"{mx / med:.1f}×", top_s])

print(f"Qwen3-0.6B 在 16 段测试集唐诗（共 {total_tokens} 个 token）上各层 down_proj 输入的通道峰值：")
print(table(["层", "最大通道", "中位通道", "最大/中位", "前 3 离群通道（编号(峰值)）"],
            rows, align=["l", "r", "r", "r", "l"]))
print(f"已保存第 {SAVE_LAYER} 层激活张量，形状 {list(act_save.shape)}。")

# 2. 录制热力图 outlier：28 层 × 24 个代表通道（峰值最高的 18 个 + 6 个常规参照通道）
peak_per_ch = mat.amax(dim=0)                                 # [3072]
top_chs = peak_per_ch.topk(18).indices.tolist()
top_set = set(top_chs)
med_val = peak_per_ch.median().item()
order_by_med = (peak_per_ch - med_val).abs().argsort().tolist()
ref_chs = [c for c in order_by_med if c not in top_set][:6]
cols = top_chs + ref_chs

heat_vals = [[math.log10(1.0 + mat[li, c].item()) for c in cols] for li in range(n_layers)]
rec = Rec(__file__)
rec.heat("outlier", "各层 down_proj 输入通道的最大绝对值（对数尺度）",
         [{"name": "16 段唐诗",
           "rows": [f"L{li:02d}" for li in range(n_layers)],
           "cols": [f"c{c}" for c in cols],
           "values": heat_vals}],
         row_label="层", col_label="通道（左 18 离群 / 右 6 常规）",
         note="颜色为 log10(1 + 通道最大绝对值)；左侧 18 列为全模型峰值最高的通道，右侧 6 列接近全模型中位水平")

# 3. 录制柱状图 channels：第 26 层前 12 大通道 + 4 个常规中位通道
v26 = mat[SAVE_LAYER]
top12 = v26.topk(12)
med26 = v26.median().item()
norm4 = [c for c in (v26 - med26).abs().argsort().tolist() if c not in set(top12.indices.tolist())][:4]
bar_chs = top12.indices.tolist() + norm4
rec.bar("channels", f"第 {SAVE_LAYER} 层前 12 大通道与 4 个中位通道",
        [f"c{c}" for c in bar_chs],
        [{"name": "最大绝对值", "values": [v26[c].item() for c in bar_chs]}],
        y={"label": "通道最大绝对值", "min": 0},
        note=f"16 段唐诗共 {total_tokens} 个 token；3072 个通道的中位峰值为 {med26:.2f}")
rec.save()
