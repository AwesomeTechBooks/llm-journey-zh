# timeout: 1200
"""六个尺寸的诗 GPT（0.9M–13.0M）：同一份语料、同一学习率和步数预算，记录损失—参数—算力。"""
import json

import torch

from common.fmt import pct, table
from common.gpt import GPTConfig, build, param_breakdown
from common.paths import ckpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_eval, seed_all, train_lm

# ANCHOR: sizes
SIZES = [
    ("0.9M", 3,  96, 3),
    ("1.6M", 4, 128, 4),
    ("3.4M", 5, 192, 6),
    ("6.8M", 5, 288, 6),
    ("11.2M", 5, 384, 6),
    ("13.0M", 6, 384, 6),
]
# ANCHOR_END: sizes

STEPS = 1200
EVAL_EVERY = 100
PATIENCE = 3
BATCH = 64
CTX = 128
LR = 1e-3
WARMUP = 100


def fmt_flops(x):
    return f"{x:.2e}"


v, dev = vocab(), device()
train_tokens = lm_tokens("train")
val_tokens = lm_tokens("val")
budget_tokens = STEPS * BATCH * CTX
print(f"语料：训练 {len(train_tokens)} token，验证 {len(val_tokens)} token，字表 {len(v)}")
print(f"训练配方：最多 {STEPS} 步，批 {BATCH}×{CTX}（预算 {budget_tokens / 1e6:.2f}M token），"
      f"lr={LR:g}，每 {EVAL_EVERY} 步评估，早停耐心 {PATIENCE}")

# 先做一次极小的 CUDA 预热，避免首组模型计时混入算子初始化开销
if dev == "cuda":
    _a = torch.randn(64, 64, device=dev, dtype=torch.bfloat16)
    _ = _a @ _a
    torch.cuda.synchronize()

cfg_rows, res_rows, records, curves = [], [], [], {}
for name, n_layer, d, n_head in SIZES:
    seed_all(0)
    cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=n_layer, n_head=n_head, d=d)
    model = build(cfg).to(dev)
    n_total = count_params(model)
    parts = param_breakdown(model)
    n_emb = parts.get("嵌入", 0)
    n_non_emb = n_total - n_emb
    emb_ratio = n_emb / n_total
    budget_flops = 6 * n_total * budget_tokens
    cfg_rows.append([
        name, n_layer, d, n_head, fmt_count(n_total), fmt_count(n_non_emb),
        pct(emb_ratio), f"{budget_tokens / 1e6:.2f}M", fmt_flops(budget_flops),
    ])

    hist = train_lm(
        model, train_tokens, val_tokens, steps=STEPS, batch_size=BATCH, lr=LR,
        warmup=WARMUP, schedule="cosine", eval_every=EVAL_EVERY, seed=0,
        device=dev, early_stop=True, patience=PATIENCE,
    )
    best_step = hist["best"]["step"]
    best_val = hist["best"]["val"]
    # early_stop=True 已恢复到最佳步数的权重，用同样的 lm_eval 在训练集上测同口径损失
    train_at_best = lm_eval(model, train_tokens, CTX, device=dev)
    tokens_best = best_step * BATCH * CTX
    flops_best = 6 * n_total * tokens_best
    flops_non_emb = 6 * n_non_emb * tokens_best
    curves[name] = hist["val"]
    res_rows.append([
        name, pct(emb_ratio), best_step, f"{best_val:.3f}", f"{train_at_best:.3f}",
        f"{tokens_best / 1e6:.2f}M", fmt_flops(flops_best), f"{hist['seconds']:.1f}",
    ])
    records.append({
        "name": name, "n_layer": n_layer, "d": d, "n_head": n_head,
        "n_total": n_total, "n_emb": n_emb, "n_non_emb": n_non_emb,
        "emb_ratio": emb_ratio, "best_step": best_step, "best_val": best_val,
        "train_at_best": train_at_best, "tokens_best": tokens_best,
        "flops_total": flops_best, "flops_non_emb": flops_non_emb,
        "seconds": hist["seconds"], "val_curve": hist["val"], "train_curve": hist["train"],
    })

print("\n六个尺寸的配置：")
cfg_cols = ["尺寸", "层", "d", "头", "总参数", "非嵌入", "嵌入占比", "预算token", "预算6ND"]
print(table(cfg_cols, cfg_rows, align=["l", "r", "r", "r", "r", "r", "r", "r", "r"]))

print("\n训练结果（按最佳验证损失）：")
res_cols = ["尺寸", "嵌入占比", "最佳步", "最佳验证", "训练损失", "已训token", "6ND(FLOPs)", "耗时(s)"]
print(table(res_cols, res_rows, align=["l", "r", "r", "r", "r", "r", "r", "r"]))

ckpt("ch14/sizes.json").write_text(
    json.dumps({"steps": STEPS, "batch": BATCH, "ctx": CTX, "lr": LR,
                "train_tokens": len(train_tokens), "val_tokens": len(val_tokens),
                "models": records}, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

rec = Rec(__file__)
rec.table("configs", "六个尺寸的配置与预算算力", cfg_cols, cfg_rows,
          align=["l", "r", "r", "r", "r", "r", "r", "r", "r"],
          note=f"词表 {len(v)}，ctx={CTX}，预算 {STEPS} 步共 {budget_tokens / 1e6:.2f}M token；6ND 按总参数估算")
rec.curve("curves", "六个尺寸的验证集损失",
          [{"name": name, "x": [s for s, _ in c], "y": [l for _, l in c]} for name, c in curves.items()],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）"},
          note=f"同一学习率 {LR:g}、批 {BATCH}×{CTX}，每 {EVAL_EVERY} 步评估，早停耐心 {PATIENCE}")
rec.curve("law", "最佳验证损失与参数量（对数横轴）",
          [{"name": "按总参数", "x": [r["n_total"] for r in records], "y": [r["best_val"] for r in records]},
           {"name": "按非嵌入参数", "x": [r["n_non_emb"] for r in records], "y": [r["best_val"] for r in records]}],
          x={"label": "参数量", "log": True},
          y={"label": "最佳验证损失（nat/字）", "log": False, "min": 4.4, "max": 5.4},
          note="横轴为对数刻度，纵轴按 4.4–5.4 局部放大；六个点对应 0.9M–13.0M")
rec.table("table", "六个尺寸的实测损失与算力", res_cols, res_rows,
          align=["l", "r", "r", "r", "r", "r", "r", "r"],
          note="本机一次运行；训练损失在最佳步数权重上按同口径评估，6ND 按最佳步数的已训 token 计算")
rec.save()
