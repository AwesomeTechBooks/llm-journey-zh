"""混合结构实测：Qwen3.5-0.8B（18 层线性 + 6 层全注意力）对比 Qwen3-0.6B（28 层全注意力）。

读取本机模型 config 的层型，分别在上下文长度 T=512、1024、2048、4096 下各生成 32 token，
递归统计缓存中所有张量的真实字节数，并测量 decode 吞吐（token/s）。
"""
import gc
import os
import statistics
import time

os.environ["TQDM_DISABLE"] = "1"

import torch
import transformers

from common.fmt import table
from common.hf import _cache_of, load
from common.rec import Rec
from common.train import device, seed_all

transformers.logging.set_verbosity_error()

CONTEXTS = [512, 1024, 2048, 4096]
GEN_STEPS = 32
SEED_TEXT = "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。床前明月光，疑是地上霜。举头望明月，低头思故乡。"


def sum_tensor_bytes(obj, seen=None):
    """递归累加对象中所有不重复张量的字节数（按 data_ptr 去重）。"""
    if seen is None:
        seen = set()
    if torch.is_tensor(obj):
        key = (obj.data_ptr(), obj.numel(), obj.element_size())
        if key in seen:
            return 0
        seen.add(key)
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(sum_tensor_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(sum_tensor_bytes(v, seen) for v in obj)
    if hasattr(obj, "__dict__"):
        return sum(sum_tensor_bytes(v, seen) for v in vars(obj).values())
    return 0


def split_cache_bytes(cache, layer_types):
    """把缓存字节数拆成线性层固定状态和全注意力层 KV cache 两部分。"""
    layers = getattr(cache, "layers", None)
    if layers is None or layer_types is None:
        total = sum_tensor_bytes(cache)
        return total, 0, total
    lin_b, full_b, seen = 0, 0, set()
    for layer, lt in zip(layers, layer_types):
        b = sum_tensor_bytes(layer, seen)
        if lt == "linear_attention":
            lin_b += b
        else:
            full_b += b
    return lin_b + full_b, lin_b, full_b


def make_prompt(tok, length, dev):
    ids = tok(SEED_TEXT, add_special_tokens=False)["input_ids"]
    rep = (ids * ((length // len(ids)) + 2))[:length]
    return torch.tensor([rep], dtype=torch.long, device=dev)


@torch.no_grad()
def measure_one(model, ids, gen_steps, layer_types):
    out = model(ids, use_cache=True)
    past = _cache_of(out)
    nxt = out.logits[0, -1].argmax().view(1, 1)
    if ids.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_steps):
        out = model(nxt, cache=past, use_cache=True)
        past = _cache_of(out)
        nxt = out.logits[0, -1].argmax().view(1, 1)
    if ids.device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    total_b, lin_b, full_b = split_cache_bytes(past, layer_types)
    return total_b, lin_b, full_b, gen_steps / dt


seed_all(0)
dev = device()

layer_rows = []
meta_notes = []
cache_series = []
speed_series = []
detail_rows = []

for name in ["Qwen3-0.6B", "Qwen3.5-0.8B"]:
    tok, model = load(name, dtype=torch.bfloat16, device=dev)
    tcfg = getattr(model.config, "text_config", model.config)
    n_layers = int(tcfg.num_hidden_layers)
    ltypes = list(getattr(tcfg, "layer_types", None) or ["full_attention"] * n_layers)
    n_lin = sum(t == "linear_attention" for t in ltypes)
    n_full = n_layers - n_lin
    kv_spec = f"{tcfg.num_key_value_heads}×{tcfg.head_dim}"
    meta_notes.append(f"{name}: vocab={tcfg.vocab_size}, intermediate={tcfg.intermediate_size}")

    # 预热两次，避开首次内核编译和显存分配抖动
    for _ in range(2):
        _ = measure_one(model, make_prompt(tok, 512, dev), 8, ltypes)

    totals_mb, lin_mb_list, tps_list = [], [], []
    totals_b = []
    for T in CONTEXTS:
        ids = make_prompt(tok, T, dev)
        tps_runs = []
        for _ in range(3):
            tb, lb, fb, tps = measure_one(model, ids, GEN_STEPS, ltypes)
            tps_runs.append(tps)
        tps = statistics.median(tps_runs)
        totals_b.append(tb)
        totals_mb.append(tb / (1024 ** 2))
        lin_mb_list.append(lb / (1024 ** 2))
        tps_list.append(tps)
        detail_rows.append([
            name, T, f"{tb / 1024 ** 2:.2f}", f"{lb / 1024 ** 2:.2f}",
            f"{fb / 1024 ** 2:.2f}", f"{tps:.1f}",
        ])
        del ids

    slope_kb = (totals_b[-1] - totals_b[0]) / (CONTEXTS[-1] - CONTEXTS[0]) / 1024
    per_layer_kb = slope_kb / n_layers
    fixed_mb = lin_mb_list[0]

    layer_rows.append([
        name, f"{n_lin} + {n_full}", kv_spec,
        f"{fixed_mb:.2f}", f"{slope_kb:.1f}", f"{per_layer_kb:.2f}",
    ])
    short_name = "Qwen3.5" if "3.5" in name else name
    cache_series.append({"name": f"{short_name} 总计" if n_lin > 0 else short_name, "x": CONTEXTS, "y": totals_mb})
    if n_lin > 0:
        cache_series.append({"name": f"{short_name} 线性", "x": CONTEXTS, "y": lin_mb_list})
    speed_series.append({"name": short_name, "x": CONTEXTS, "y": tps_list})

    del model, tok
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()

print("两款模型的层型配置（读自 config.json）与实测缓存斜率（斜率单位 KB/tok）：")
print(table(["模型", "层型(线+全)", "全层 KV", "固定态(MB)", "总斜率", "每层斜率"],
            layer_rows, align=["l", "l", "r", "r", "r", "r"]))
print("文本主干规模：" + "；".join(meta_notes))
print(f"\n不同上下文长度下的缓存与 decode 吞吐（bf16，batch=1，各生成 {GEN_STEPS} token）：")
print(table(["模型", "上下文 T", "总缓存(MB)", "线性状态(MB)", "全注意力KV(MB)", "decode(tok/s)"],
            detail_rows, align=["l", "r", "r", "r", "r", "r"]))

rec = Rec(__file__)
rec.table("layers", "层型结构与每层缓存增长斜率",
          ["模型", "层型(线+全)", "全层 KV", "固定态(MB)", "总斜率", "每层斜率"],
          layer_rows, align=["l", "l", "r", "r", "r", "r"],
          note="层型读自各自 config.json；斜率单位 KB/tok，由 T=512 与 4096 的缓存差除以 3584 算得")
rec.curve("cache", "缓存字节数随上下文长度的增长", cache_series,
          x={"label": "提示长度 T（token）"},
          y={"label": "缓存大小（MB）", "min": 0},
          note=f"bf16、batch=1、各生成 {GEN_STEPS} token 后递归统计缓存内全部张量字节数")
rec.curve("speed", "decode 吞吐随上下文长度的变化", speed_series,
          x={"label": "提示长度 T（token，对数刻度）", "log": True},
          y={"label": "decode 吞吐（token/s）", "min": 0},
          note=f"本机一次运行，bf16、batch=1、贪心生成 {GEN_STEPS} token；Qwen3.5 主干规模更大且线性层走 PyTorch 参考实现")
rec.save()
