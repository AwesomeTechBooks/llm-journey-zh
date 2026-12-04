"""三种 Transformer 结构的注意力掩码矩阵，以及 BERT 的 80/10/10 掩码规则实测。"""
import math

import torch

from common.fmt import pct, table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import seed_all
from mlm import arch_masks, mlm_mask

seed_all(0)

T, SRC_LEN = 8, 4
masks = arch_masks(T=T, src_len=SRC_LEN)

# 用同一组随机 Q、K 计算三种掩码下的 softmax 注意力权重，对比可见范围和平均熵
d = 64
q = torch.randn(T, d)
k = torch.randn(T, d)
scores = (q @ k.T) / math.sqrt(d)

arch_rows = []
names = {"enc": "仅编码器（双向）", "dec": "仅解码器（因果）", "enc_dec": "编码器-解码器"}
for key, label in names.items():
    m = masks[key]
    att = scores.masked_fill(~m, float("-inf")).softmax(-1)
    ent = float(-(att * att.clamp_min(1e-12).log()).sum(-1).mean())
    vis = int(m.sum())
    arch_rows.append([label, f"{vis}/{T * T}", pct(vis / (T * T)), round(vis / T, 2), round(ent, 3)])

print("三种结构的注意力掩码（T=8，编码器-解码器取 4 源 + 4 目标）：")
print(table(["结构", "可见格子", "可见比例", "平均每行可见", "注意力平均熵"], arch_rows))

# 在真实唐诗 token 流（前 10 万个位置）上实测 BERT 的 15% 采样 + 80/10/10 规则
v = vocab()
mask_id = len(v)
tokens = lm_tokens("train")[:100_000].view(1, -1)
gen = torch.Generator().manual_seed(0)
_, _, (chosen, to_mask, to_rand) = mlm_mask(tokens, mask_id, len(v) + 1, prob=0.15, gen=gen)

n_can = int((tokens >= 4).sum())
n_chosen = int(chosen.sum())
n_mask = int(to_mask.sum())
n_rand = int(to_rand.sum())
n_keep = n_chosen - n_mask - n_rand

rule_rows = [
    ["选中算损失的位置", n_chosen, pct(n_chosen / n_can, 2), "占非特殊字（目标 15%）"],
    ["替换为 <mask>", n_mask, pct(n_mask / n_chosen, 2), "占选中位置（目标 80%）"],
    ["替换为随机字", n_rand, pct(n_rand / n_chosen, 2), "占选中位置（目标 10%）"],
    ["保持原字不变", n_keep, pct(n_keep / n_chosen, 2), "占选中位置（目标 10%）"],
]
print("\n唐诗前 100,000 位置（普通字 %d）上的 MLM 80/10/10 实测：" % n_can)
print(table(["类别", "位置数", "实测比例", "说明"], rule_rows, align=["l", "r", "r", "l"]))

# 录制三种掩码矩阵热力图（1=可见，0=遮蔽）
chars_plain = list("床前明月光，疑是")
chars_ed = ["编:白", "编:日", "编:依", "编:山", "解:黄", "解:河", "解:入", "解:海"]
samples = [
    {"name": names["enc_dec"], "rows": chars_ed, "cols": chars_ed, "values": masks["enc_dec"].int().tolist()},
    {"name": names["dec"], "rows": chars_plain, "cols": chars_plain, "values": masks["dec"].int().tolist()},
    {"name": names["enc"], "rows": chars_plain, "cols": chars_plain, "values": masks["enc"].int().tolist()},
]
rec = Rec(__file__)
rec.heat(
    "heat",
    "三种结构的注意力可见掩码（T=8）",
    samples=samples,
    row_label="查询位置（当前字）",
    col_label="被看位置（上下文）",
    range=[0, 1],
    samples_label="结构",
    note="1 表示允许注意，0 表示遮蔽；编码器-解码器前 4 位为编码器、后 4 位为解码器",
)
rec.save()
