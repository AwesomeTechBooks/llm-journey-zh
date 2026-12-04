# needs: ch17/17_3_gqa_quality
"""简化版 MLA（64 维潜向量）训练 700 步（3 种子），对比 MHA/GQA/MQA，并测矩阵吸收 vs 朴素还原速度。"""
import statistics
import time

import torch

from ch17.mla import build_mla_gpt, set_absorb
from common.fmt import table
from common.gpt import GPTConfig, build as build_std, load as load_gpt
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
D_C = 64
PROMPT = "床前明月光，疑是地上霜。"
GEN_STEPS = 100
BENCH_REPS = 5


@torch.no_grad()
def mla_generate(model, prompt_ids, steps=GEN_STEPS):
    """用潜向量缓存逐字贪心生成 steps 个字，返回生成 id 列表和最终缓存总字节数。"""
    dev = prompt_ids.device
    caches = [dict() for _ in model.blocks]
    out = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        logits, _, _ = model(prompt_ids, caches=caches, start=0)
        for _ in range(steps):
            nxt = int(logits[0, -1].argmax())
            out.append(nxt)
            pos = caches[0]["c"].shape[1]
            nxt_t = torch.tensor([[nxt]], device=dev)
            logits, _, _ = model(nxt_t, caches=caches, start=pos)
    cache_bytes = sum(c["c"].numel() * c["c"].element_size() for c in caches)
    return out, cache_bytes, caches[0]["c"].shape[1]


@torch.no_grad()
def bench_mla_decode(model, prompt_ids, absorb, steps=GEN_STEPS, reps=BENCH_REPS):
    """测 MLA 整网解码速度（absorb=True 为权重预吸收版，False 为每步还原 K/V 的朴素版）。"""
    set_absorb(model, absorb)
    model.eval()
    mla_generate(model, prompt_ids, 16)
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out, cache_bytes, total_len = mla_generate(model, prompt_ids, steps)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return out, steps / statistics.median(times), cache_bytes, total_len


@torch.no_grad()
def bench_layer_long_ctx(layer, batch=8, seq_lens=(128, 1024, 4096), reps=30):
    """单层 MLA 在不同已缓存长度 S 下的单步解码耗时：隔离展示矩阵吸收在长上下文下的收益。"""
    dev = next(layer.parameters()).device
    layer.eval()
    x = torch.randn(batch, 1, layer.cfg.d, device=dev, dtype=torch.bfloat16)
    out_rows = []
    for S in seq_lens:
        c_buf = torch.randn(batch, S, layer.d_c, device=dev, dtype=torch.bfloat16)
        res = {}
        for name, absorb in [("naive", False), ("absorb", True)]:
            layer.absorb = absorb
            if absorb:
                layer.prepare_absorb()
            for _ in range(5):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    layer(x, cache={"c": c_buf})
            times = []
            for _ in range(reps):
                cache = {"c": c_buf}
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    layer(x, cache=cache)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
            res[name] = statistics.median(times)
        out_rows.append((S, res["naive"], res["absorb"], res["naive"] / res["absorb"]))
    return out_rows


dev = device()
v = vocab()
train_tokens = lm_tokens("train")
val_tokens = lm_tokens("val")
p_ids = torch.tensor([v.encode(PROMPT)], dtype=torch.long, device=dev)

# 读取 17.3 节同配方、同 3 个种子的 MHA / GQA-2 / MQA-1 结果
_, mha_data = load_gpt(ckpt("ch17/mha.pt"), device=dev)
_, gqa_data = load_gpt(ckpt("ch17/gqa2.pt"), device=dev)
_, mqa_data = load_gpt(ckpt("ch17/mqa1.pt"), device=dev)

cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384, n_kv_head=6)
mla_vals, total_sec = [], 0.0
mla_model = None

for s in SEEDS:
    seed_all(s)
    std_init = {k: t.detach().clone() for k, t in build_std(cfg).state_dict().items()
                if not (".attn.k." in k or ".attn.v." in k)}
    seed_all(s)
    m = build_mla_gpt(cfg, d_c=D_C)
    m.load_state_dict(std_init, strict=False)
    m = m.to(dev)
    hist = train_lm(m, train_tokens, val_tokens, steps=STEPS, batch_size=BATCH_SIZE,
                    lr=LR, warmup=WARMUP, eval_every=EVAL_EVERY, seed=s, device=dev)
    mla_vals.append(hist["val"][-1][1])
    total_sec += hist["seconds"]
    if s == 0:
        mla_model = m
    else:
        del m

mla_mean = statistics.mean(mla_vals)

# 1. 验证权重吸收与朴素还原在 fp32 下数学等价
mla_model.eval()
with torch.no_grad():
    c_naive = [dict() for _ in mla_model.blocks]
    c_absorb = [dict() for _ in mla_model.blocks]
    set_absorb(mla_model, False)
    lg_n, _, _ = mla_model(p_ids, caches=c_naive, start=0)
    nxt_t = torch.tensor([[int(lg_n[0, -1].argmax())]], device=dev)
    lg_n2, _, _ = mla_model(nxt_t, caches=c_naive, start=p_ids.shape[1])

    set_absorb(mla_model, True)
    lg_a, _, _ = mla_model(p_ids, caches=c_absorb, start=0)
    lg_a2, _, _ = mla_model(nxt_t, caches=c_absorb, start=p_ids.shape[1])
    max_diff = float((lg_n2 - lg_a2).abs().max())

# 2. 整网解码测速：吸收版 vs 朴素版
out_abs, tps_abs, cache_bytes, total_len = bench_mla_decode(mla_model, p_ids, absorb=True)
out_nav, tps_nav, _, _ = bench_mla_decode(mla_model, p_ids, absorb=False)
mla_bpt = cache_bytes // total_len
gen_match = sum(a == b for a, b in zip(out_abs, out_nav))

# 3. 单层长上下文单步解码：看 S 拉长后“不吸收”到底有多慢
layer_bench = bench_layer_long_ctx(mla_model.blocks[0].attn)

# 汇总表与柱状图
def fmt_range(vals):
    return f"{min(vals):.3f}–{max(vals):.3f}"


mha_bpt = int(mha_data["bpt"])
gqa_bpt = int(gqa_data["bpt"])
mqa_bpt = int(mqa_data["bpt"])
summary_rows = [
    ["MHA (H_kv=6)", fmt_count(count_params(build_std(cfg))), f"{mha_bpt:,} B", "1.00x",
     f"{float(mha_data['val']):.3f}", fmt_range(mha_data["val_seeds"])],
    ["GQA (H_kv=2)", fmt_count(count_params(build_std(GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384, n_kv_head=2)))),
     f"{gqa_bpt:,} B", f"1/{mha_bpt // gqa_bpt}", f"{float(gqa_data['val']):.3f}", fmt_range(gqa_data["val_seeds"])],
    ["MQA (H_kv=1)", fmt_count(count_params(build_std(GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384, n_kv_head=1)))),
     f"{mqa_bpt:,} B", f"1/{mha_bpt // mqa_bpt}", f"{float(mqa_data['val']):.3f}", fmt_range(mqa_data["val_seeds"])],
    [f"MLA (d_c={D_C})", fmt_count(count_params(mla_model)), f"{mla_bpt:,} B", f"1/{mha_bpt // mla_bpt}",
     f"{mla_mean:.3f}", fmt_range(mla_vals)],
]

print(f"简化 MLA：d_c={D_C}，6 层，{STEPS} 步 × {len(SEEDS)} 种子（单次平均 {total_sec / len(SEEDS):.1f}s）")
print(f"权重吸收与朴素还原的 fp32 最大 logit 差：{max_diff:.2e}；bf16 续写 {GEN_STEPS} 字一致：{gen_match}/{GEN_STEPS}")
print(f"整网续写 {GEN_STEPS} 字：吸收版 {tps_abs:.1f} token/s，朴素版 {tps_nav:.1f} token/s")
print(f"实测缓存总字节：{cache_bytes:,} B / {total_len} token = {mla_bpt:,} B/token（公式：6×{D_C}×2 = {6*D_C*2} B）\n")
header = ["结构", "参数量", "bf16 缓存/tok", "相对 MHA", "验证损失均值(nat/字)", "损失范围"]
print(table(header, summary_rows, align=["l", "r", "r", "r", "r", "r"]))

print("\n单层 MLA 单步解码耗时（batch=8，bf16，30 遍中位数）：")
l_rows = [[S, f"{tn:.3f}", f"{ta:.3f}", f"{sp:.2f}x"] for S, tn, ta, sp in layer_bench]
print(table(["已缓存长度 S", "朴素还原(ms)", "矩阵吸收(ms)", "吸收加速"], l_rows))

rec = Rec(__file__)
rec.bar("cache_per_token", "四种注意力的每 token 缓存",
        ["MHA (6头)", "GQA (2头)", "MQA (1头)", f"MLA (d_c={D_C})"],
        [{"name": "每 token 缓存（字节）", "values": [mha_bpt, gqa_bpt, mqa_bpt, mla_bpt]}],
        y={"label": "字节 / token", "min": 0},
        note="6 层、d=384、bf16；简化 MLA 只缓存 64 维潜向量，相当于 MHA 的 1/12")
rec.table("summary", "简化 MLA 与 MHA、GQA、MQA 综合对比",
          header, summary_rows, align=["l", "r", "r", "r", "r", "r"],
          note=f"MHA/GQA/MQA 取自 17.3 节同配方 {STEPS} 步 3 种子结果；MLA 同为 {STEPS} 步 3 种子（不含解耦 RoPE）")
rec.save()
