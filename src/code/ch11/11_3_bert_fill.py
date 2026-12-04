"""用开源预训练模型 bert-base-chinese 做古诗完形填空。"""
import torch
from transformers import AutoModelForMaskedLM, logging as hf_logging

from common.fmt import pct, table
from common.hf import fill_mask, load
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all

hf_logging.set_verbosity_error()
seed_all(0)
dev = device()

tok, model = load(
    "bert-base-chinese", dtype=torch.float32, device=dev,
    model_cls=AutoModelForMaskedLM, use_kernels=False,
)
cfg = model.config
print(f"模型：bert-base-chinese，参数 {fmt_count(count_params(model))}（{count_params(model):,}）")
print(f"结构：{cfg.num_hidden_layers} 层，d={cfg.hidden_size}，{cfg.num_attention_heads} 头，词表 {cfg.vocab_size}")

PROMPTS = [
    "床前明月光，疑是地[MASK]霜。",
    "白日依山[MASK]，黄河入海流。",
    "举头望明[MASK]，低头思故乡。",
]

results = {}
table_rows = []
for s in PROMPTS:
    cands = fill_mask(model, tok, s, k=10)[0]
    results[s] = cands
    top1_ch, top1_p = cands[0]
    top5_str = "  ".join(f"{ch}({p:.3f})" for ch, p in cands[:5])
    table_rows.append([s, top1_ch, round(top1_p, 4), top5_str])

print("\n三个诗句填空的前 5 个候选：")
print(table(["输入", "top-1", "概率", "前 5 候选（概率）"], table_rows, align=["l", "l", "r", "l"], digits=4))

first = PROMPTS[0]
print(f"\n“{first}”的前 10 个候选：")
print(table(
    ["排名", "候选字", "概率"],
    [[i + 1, ch, pct(p, 2)] for i, (ch, p) in enumerate(results[first])],
    align=["r", "l", "r"],
))

# 对照：去掉上下文或句号时，BERT 的预测如何变化
probes = [
    "疑是地[MASK]霜",
    "白日依山[MASK]",
    "疑是地[MASK]",
]
probe_rows = []
for s in probes:
    cands = fill_mask(model, tok, s, k=4)[0]
    probe_rows.append([s, "  ".join(f"{ch}({p:.3f})" for ch, p in cands)])
print("\n去掉上下文或句号后的对照：")
print(table(["残缺输入", "前 4 候选（概率）"], probe_rows, align=["l", "l"]))

rec = Rec(__file__)
rec.bar(
    "bar",
    "BERT 填“疑是地[MASK]霜”前 10 候选",
    categories=[ch for ch, _ in results[first]],
    series=[{"name": "概率", "values": [p for _, p in results[first]]}],
    y={"label": "概率", "unit": "%", "percent": True, "min": 0},
    horizontal=True,
    note="完整输入“床前明月光，疑是地[MASK]霜。”，bert-base-chinese（fp32）直接输出",
)
rec.table(
    "table",
    "BERT 填三个诗句空的前 5 个候选",
    columns=["输入", "top-1", "概率", "前 5 候选（概率）"],
    rows=table_rows,
    align=["l", "l", "r", "l"],
    note="每联挖一个空，由 AutoModelForMaskedLM 直接给出 softmax 概率",
)
rec.save()
