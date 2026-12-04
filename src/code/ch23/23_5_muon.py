"""Muon 与 AdamW 公平对比：各扫 3 个学习率（800 步、同种子），取各自最优比较损失与纯训练耗时。"""
import time

import torch

from common import fmt, gpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_batches, seed_all, train_lm
from muon import Muon, newton_schulz

STEPS = 800
WARMUP = 100
WD = 0.1
BATCH, CTX = 64, 128
EVAL_EVERY = 80
BENCH_STEPS = 50
SEED = 0

# Liu 等 2025 乘 0.2*sqrt(max(A,B)) 后复用 AdamW 学习率范围，两边扫同一组三档
LRS = [3e-4, 1e-3, 3e-3]


def bench_train_step(cfg, train_tok, use_muon, lr, dev):
    """不含验证评估，单独测纯训练单步耗时及 optimizer.step() 占比。"""
    seed_all(SEED)
    model = gpt.build(cfg).to(dev)
    if use_muon:
        opt = Muon(model, lr=lr, weight_decay=WD)
    else:
        decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
        no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": WD}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95), fused=(dev == "cuda"),
        )
    gen = torch.Generator().manual_seed(SEED)
    model.train()
    # 先热身 5 步
    for _ in range(5):
        x, y = lm_batches(train_tok, BATCH, CTX, gen, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    if dev == "cuda":
        torch.cuda.synchronize()
    total_t, opt_t = 0.0, 0.0
    for _ in range(BENCH_STEPS):
        t0 = time.perf_counter()
        x, y = lm_batches(train_tok, BATCH, CTX, gen, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_opt = time.perf_counter()
        opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        total_t += t1 - t0
        opt_t += t1 - t_opt
    return 1000.0 * total_t / BENCH_STEPS, 1000.0 * opt_t / BENCH_STEPS


v, dev = vocab(), device()
train_tok, val_tok = lm_tokens("train"), lm_tokens("val")
cfg = gpt.GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384)

# 先在真实尺寸的倾斜矩阵上量一下 Newton-Schulz 5 步对奇异值分布的拉平效果
seed_all(SEED)
u, _, vt = torch.linalg.svd(torch.randn(384, 384, device=dev), full_matrices=False)
raw_sv = torch.logspace(0, -2, 384, device=dev)
M = (u * raw_sv) @ vt
sv_before = torch.linalg.svdvals(M.float())
sv_after = torch.linalg.svdvals(newton_schulz(M, steps=5).float())

# 预热 CUDA 内核，避免第一组多算初始化时间
_warm = gpt.build(cfg).to(dev)
train_lm(_warm, train_tok, val_tok, steps=3, batch_size=BATCH, lr=1e-3, warmup=1,
         eval_every=10, seed=SEED, device=dev)
del _warm

sweep_series, sweep_rows = [], []
best_curves, summary_rows = [], []
n_params, muon_n, adam_n = None, 0, 0

for name, use_muon in [("AdamW", False), ("Muon", True)]:
    xs, ys = [], []
    best = None
    for lr in LRS:
        seed_all(SEED)
        model = gpt.build(cfg).to(dev)
        n_params = count_params(model)
        opt = Muon(model, lr=lr, weight_decay=WD) if use_muon else None
        if use_muon and muon_n == 0:
            muon_n = sum(p.numel() for p in opt.param_groups[0]["params"])
            adam_n = n_params - muon_n
        hist = train_lm(model, train_tok, val_tok, steps=STEPS, batch_size=BATCH, lr=lr, warmup=WARMUP,
                        schedule="cosine", min_ratio=0.1, weight_decay=WD, clip=1.0,
                        eval_every=EVAL_EVERY, seed=SEED, device=dev, optimizer=opt)
        final_val = hist["val"][-1][1]
        xs.append(lr)
        ys.append(final_val)
        sweep_rows.append([name, f"{lr:g}", round(final_val, 3)])
        if best is None or final_val < best["val"]:
            best = {"lr": lr, "val": final_val, "hist": hist}

    sweep_series.append({"name": name, "x": xs, "y": ys})
    pts = [(s, l) for s, l in best["hist"]["val"] if s >= EVAL_EVERY]
    best_curves.append({"name": f"{name} (lr={best['lr']:g})",
                        "x": [s for s, _ in pts], "y": [l for _, l in pts]})
    step_ms, opt_ms = bench_train_step(cfg, train_tok, use_muon, best["lr"], dev)
    summary_rows.append([name, f"{best['lr']:g}", round(best["val"], 3),
                         f"{step_ms:.1f}", fmt.pct(opt_ms / step_ms)])

print(f"Newton-Schulz（384x384，5 步）奇异值范围：前 [{sv_before.min():.3f}, {sv_before.max():.3f}]"
      f" -> 后 [{sv_after.min():.3f}, {sv_after.max():.3f}]")
print(f"诗 GPT（{fmt_count(n_params)} 参数：Muon 管 {fmt_count(muon_n)}，AdamW 管 {fmt_count(adam_n)}；{STEPS} 步）")
print(fmt.table(["优化器", "峰值学习率", "最终验证损失"], sweep_rows))
print(fmt.table(["优化器", "最优学习率", "最终验证损失", "每步耗时(ms)", "优化器占比"], summary_rows))

rec = Rec(__file__)
rec.curve("lr_sweep", "学习率扫描：Muon 与 AdamW 的最终验证损失", sweep_series,
          x={"label": "峰值学习率", "log": True}, y={"label": "交叉熵（nat）"},
          note=f"13M 诗 GPT，每点训练 {STEPS} 步（{WARMUP} 步预热+余弦衰减，wd={WD}），同初始权重与批序")
rec.curve("val_loss", "各自最优学习率下的验证集损失", best_curves,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
          note=f"从第 {EVAL_EVERY} 步起绘；取上表各自最优学习率，wd={WD}，同初始权重与批序，本机一次运行")
rec.table("summary", "Muon 与 AdamW 最优配置对比",
          ["优化器", "最优学习率", "最终验证损失", "每步耗时(ms)", "优化器占比"],
          summary_rows, align=["l", "r", "r", "r", "r"],
          note=f"每步耗时与优化器占比为不含验证评估的 {BENCH_STEPS} 步纯训练均值")
rec.save()
