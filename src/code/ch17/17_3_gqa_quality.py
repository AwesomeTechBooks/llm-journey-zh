# timeout: 720
"""诗 GPT 上比较 MHA（6 KV 头）、GQA（2 KV 头）和 MQA（1 KV 头）的损失、缓存和生成速度。"""
import statistics
import time

import torch

from ch17.gqa import build_gqa_gpt
from common.fmt import table
from common.gpt import GPTConfig, build, save
from common.paths import ckpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all, train_lm

STEPS = 700
EVAL_EVERY = 100
SEEDS = (0, 1, 2)
BATCH_SIZE = 64
LR = 1e-3
WARMUP = 100
CTX = 128
PROMPT = "床前明月光，疑是地上霜。"
GEN_STEPS = 100
BENCH_REPS = 5

# ANCHOR: gqa_configs
VARIANTS = [
    ("MHA (H_kv=6)", 6, "ch17/mha.pt"),
    ("GQA (H_kv=2)", 2, "ch17/gqa2.pt"),
    ("MQA (H_kv=1)", 1, "ch17/mqa1.pt"),
]
# ANCHOR_END: gqa_configs


@torch.no_grad()
def bench_decode(model, prompt_ids, steps=GEN_STEPS, reps=BENCH_REPS):
    """bf16 贪心解码（带 KV cache），返回中位吞吐（tok/s）。"""
    dev = prompt_ids.device
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        model.generate(prompt_ids, 16, greedy=True, use_cache=True)
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            model.generate(prompt_ids, steps, greedy=True, use_cache=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return steps / statistics.median(times)


def kv_bytes_per_token(cfg, elem_bytes=2):
    return 2 * cfg.n_layer * cfg.n_kv_head * (cfg.d // cfg.n_head) * elem_bytes


dev = device()
v = vocab()
train_tokens = lm_tokens("train")
val_tokens = lm_tokens("val")
p_ids = torch.tensor([v.encode(PROMPT)], dtype=torch.long, device=dev)

base_cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384, n_kv_head=6)
mha_bpt = kv_bytes_per_token(base_cfg)

# 每个种子先建一份 MHA 取公共初值，确保除 K/V 投影外三种结构完全同起点
base_inits = {}
for s in SEEDS:
    seed_all(s)
    base_inits[s] = {k: t.detach().clone() for k, t in build(base_cfg).state_dict().items()
                     if not (".attn.k." in k or ".attn.v." in k)}

rows, mean_losses = [], []
print(f"配置：6 层，d=384，6 个 Q 头，ctx={CTX}，batch={BATCH_SIZE}，{STEPS} 步，lr={LR:g}，{len(SEEDS)} 个种子 {SEEDS}")
for label, n_kv, save_name in VARIANTS:
    cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384, n_kv_head=n_kv)
    bpt = kv_bytes_per_token(cfg)
    seed_vals, seed_tps, total_sec = [], [], 0.0
    seed0_model = None

    for s in SEEDS:
        seed_all(s)
        model = build_gqa_gpt(cfg)
        model.load_state_dict(base_inits[s], strict=False)
        model = model.to(dev)
        hist = train_lm(model, train_tokens, val_tokens, steps=STEPS, batch_size=BATCH_SIZE,
                        lr=LR, warmup=WARMUP, eval_every=EVAL_EVERY, seed=s, device=dev)
        seed_vals.append(hist["val"][-1][1])
        total_sec += hist["seconds"]
        seed_tps.append(bench_decode(model, p_ids))
        if s == 0:
            seed0_model = model
        else:
            del model

    mean_v = statistics.mean(seed_vals)
    mean_tps = statistics.mean(seed_tps)
    lo_v, hi_v = min(seed_vals), max(seed_vals)
    n_params = count_params(seed0_model)
    save(seed0_model, ckpt(save_name), step=STEPS, val=mean_v, val_seeds=seed_vals,
         tps=mean_tps, tps_seeds=seed_tps, bpt=bpt)
    del seed0_model

    mean_losses.append(round(mean_v, 3))
    ratio_str = "1.00x" if n_kv == 6 else f"1/{mha_bpt // bpt}"
    rows.append([
        label,
        fmt_count(n_params),
        f"{bpt:,} B ({ratio_str})",
        f"{mean_v:.3f}",
        f"{lo_v:.3f}–{hi_v:.3f}",
        f"{mean_tps:.1f}",
    ])

header = ["结构", "参数量", "bf16 缓存/tok", "验证损失均值(nat/字)", "损失范围", "生成(tok/s)"]
print(table(header, rows, align=["l", "r", "r", "r", "r", "r"]))

rec = Rec(__file__)
rec.bar("quality", f"MHA、GQA、MQA 的 {STEPS} 步验证损失",
        [name for name, _, _ in VARIANTS],
        [{"name": "验证集损失（nat/字）", "values": mean_losses}],
        y={"label": "交叉熵（nat/字）", "min": 0},
        note=f"诗 GPT（6 层，d=384，6 Q 头），{STEPS} 步，3 个种子 {SEEDS} 共享非 KV 初值")
rec.table("cache_and_speed", "MHA、GQA 与 MQA 的缓存、损失与速度对比",
          header, rows, align=["l", "r", "r", "r", "r", "r"],
          note=f"生成速度为 3 个种子各续写 {GEN_STEPS} 字的 {BENCH_REPS} 遍中位数再平均")
rec.save()
