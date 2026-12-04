"""Qwen3-0.6B 的 KV cache 字节精确统计、显存增量对账，以及多种注意力的显存账本。"""
import json
from pathlib import Path

import torch

from common.fmt import fmt_bytes, table
from common.hf import cache_of, load as load_hf
from common.paths import model_path
from common.rec import Rec
from common.train import device

CHECKPOINTS = [128, 256, 512, 1024, 1536, 2048]
PROMPT = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"


# ANCHOR: cache_bytes
def measure_cache_bytes(cache):
    """遍历缓存里每一层的 K、V 张量，累加精确字节数和张量形状。"""
    total, sample_shape = 0, None
    layers = getattr(cache, "layers", None)
    if layers is not None:
        pairs = [(ly.keys, ly.values) for ly in layers]
    elif hasattr(cache, "key_cache"):
        pairs = list(zip(cache.key_cache, cache.value_cache))
    else:
        pairs = list(cache)
    for k, v in pairs:
        if sample_shape is None:
            sample_shape = tuple(k.shape)
        total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total, sample_shape, len(pairs)
# ANCHOR_END: cache_bytes


def read_cfg(name):
    return json.loads((Path(model_path(name)) / "config.json").read_text(encoding="utf-8"))


dev = device()
cfg06 = read_cfg("Qwen3-0.6B")
cfg17 = read_cfg("Qwen3-1.7B")

tok, model = load_hf("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
L = cfg06["num_hidden_layers"]
Hq = cfg06["num_attention_heads"]
Hkv = cfg06["num_key_value_heads"]
hd = cfg06["head_dim"]
elem_bytes = next(model.parameters()).element_size()
formula_per_tok = 2 * L * Hkv * hd * elem_bytes

# 预热一次，让 cuBLAS 工作区与内部缓冲就位，避免混入基线显存
ids = tok(PROMPT, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
with torch.no_grad():
    warm = model(ids, use_cache=True, logits_to_keep=1)
    del warm
torch.cuda.synchronize()
torch.cuda.empty_cache()
base_alloc = torch.cuda.memory_allocated()

# 连续带缓存解码到 2048 token，在每个检查点核对公式、张量字节和显存分配增量
measured_x, formula_mb, tensor_mb, alloc_mb = [], [], [], []
check_rows = []
sample_shape, n_layers = None, 0

with torch.no_grad():
    out = model(ids, use_cache=True, logits_to_keep=1)
    past = cache_of(out)
    nxt = out.logits[:, -1:].argmax(dim=-1)
    del out
    cur_len = ids.shape[1]
    target_max = max(CHECKPOINTS)
    cp_set = set(CHECKPOINTS)
    while cur_len < target_max:
        out = model(nxt, cache=past, use_cache=True, logits_to_keep=1)
        past = cache_of(out)
        nxt = out.logits[:, -1:].argmax(dim=-1)
        del out
        cur_len += 1
        if cur_len in cp_set:
            torch.cuda.synchronize()
            t_bytes, sample_shape, n_layers = measure_cache_bytes(past)
            f_bytes = cur_len * formula_per_tok
            d_alloc = torch.cuda.memory_allocated() - base_alloc
            measured_x.append(cur_len)
            formula_mb.append(round(f_bytes / (1024 ** 2), 2))
            tensor_mb.append(round(t_bytes / (1024 ** 2), 2))
            alloc_mb.append(round(d_alloc / (1024 ** 2), 2))
            check_rows.append([
                cur_len,
                f"{f_bytes / (1024 ** 2):.2f}",
                f"{t_bytes / (1024 ** 2):.2f}",
                f"{d_alloc / (1024 ** 2):.2f}",
                f"{(d_alloc - t_bytes) / (1024 ** 2):+.2f}",
            ])
    del past, nxt

weight_bytes = sum(p.numel() * p.element_size() for p in {id(p): p for p in model.parameters()}.values())
print(f"Qwen3-0.6B：权重 {fmt_bytes(weight_bytes)}，L={L}，H_q={Hq}，H_kv={Hkv}，d_h={hd}，精度 {elem_bytes} B (bf16)")
print(f"Qwen3-1.7B：hidden={cfg17['hidden_size']}（0.6B 为 {cfg06['hidden_size']}），"
      f"intermediate={cfg17['intermediate_size']}（0.6B 为 {cfg06['intermediate_size']}），"
      f"但 L={cfg17['num_hidden_layers']}，H_kv={cfg17['num_key_value_heads']}，d_h={cfg17['head_dim']} 完全相同")
print(f"单 token 公式：2 × {L} × {Hkv} × {hd} × {elem_bytes} = {formula_per_tok:,} B = {formula_per_tok / 1024:.1f} KB")
print(f"2048 长度时单层 K 张量形状：{sample_shape}，共 {n_layers} 层\n")

print(table(["上下文长度", "公式(MB)", "张量精确(MB)", "显存增量(MB)", "差值(MB)"], check_rows))

# 多种架构在 1k / 4k / 32k 下的显存账本（以 Qwen3 的 28 层、d_h=128、bf16 为基准）
# MLA 反事实按 DeepSeek-V2 论文表 1 比例：每层存 (d_c + d_h^R) = (4 + 0.5) * d_h = 576 维
mla_per_tok = L * int(4.5 * hd) * elem_bytes
schemes = [
    ("Qwen3-0.6B (GQA-8)", f"L=28, H_kv=8, h={cfg06['hidden_size']}", formula_per_tok),
    ("Qwen3-1.7B (GQA-8)", f"L=28, H_kv=8, h={cfg17['hidden_size']}", 2 * cfg17["num_hidden_layers"] * cfg17["num_key_value_heads"] * cfg17["head_dim"] * elem_bytes),
    ("反事实：改 MHA", "L=28, H_kv=16", 2 * L * Hq * hd * elem_bytes),
    ("反事实：改 MQA", "L=28, H_kv=1", 2 * L * 1 * hd * elem_bytes),
    ("反事实：改 MLA*", "L=28, 潜维 576/层", mla_per_tok),
]
acct_rows = []
for name, desc, bpt in schemes:
    acct_rows.append([
        name,
        desc,
        f"{bpt / 1024:.1f} KB",
        fmt_bytes(bpt * 1024),
        fmt_bytes(bpt * 4096),
        fmt_bytes(bpt * 32768),
    ])

print("\n不同注意力在 1k / 4k / 32k 上下文下的 KV cache 账本（bf16，batch=1）：")
print(table(["方案", "缓存维度", "每 token", "1k (1024)", "4k (4096)", "32k (32768)"],
            acct_rows, align=["l", "l", "r", "r", "r", "r"]))
print("* MLA 反事实按 DeepSeek-V2 论文比例（4.5 × d_h = 576 维/层，相当于 2.25 个 KV 头）估算。")

rec = Rec(__file__)
rec.curve("cache_growth", "Qwen3-0.6B 的 KV cache 随上下文长度增长",
          [{"name": "公式估算", "x": measured_x, "y": formula_mb},
           {"name": "张量精确统计", "x": measured_x, "y": tensor_mb, "dash": True},
           {"name": "显存分配增量", "x": measured_x, "y": alloc_mb, "dash": True}],
          x={"label": "上下文长度（token）"},
          y={"label": "KV cache 显存（MB）", "min": 0},
          note="本机 Qwen3-0.6B（bf16，batch=1）逐 token 解码实测；公式按 112 KB/token，1 MB = 1024² 字节")
rec.table("account", "不同注意力结构的缓存账本",
          ["方案", "缓存维度", "每 token", "1k", "4k", "32k"],
          acct_rows, align=["l", "l", "r", "r", "r", "r"],
          note="* MLA 按 DeepSeek-V2 的 576 维/层估，K/V 共用潜向量、不乘 2；其余为 28 层、d_h=128 基准的反事实换算")
rec.save()
