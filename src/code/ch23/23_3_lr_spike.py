"""学习率过大与梯度裁剪：对比 3e-4、3e-3、3e-2（裁剪与不裁剪）的损失尖峰与发散。"""
import math

import torch

from common import fmt, gpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fit, fmt_count, lm_batches, lm_eval, seed_all

STEPS = 300
WARMUP = 0
BATCH, CTX, WD = 64, 128, 0.1
SEED = 0

CONFIGS = [
    ("lr=3e-4, clip=1.0", 3e-4, 1.0),
    ("lr=3e-3, clip=1.0", 3e-3, 1.0),
    ("lr=3e-2, clip=1.0", 3e-2, 1.0),
    ("lr=3e-2, 不裁剪", 3e-2, None),
]


def make_adamw(model, lr, wd, dev):
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=(dev == "cuda"),
    )


def grad_norm_now(model):
    norms = [p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
    return float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.0


v, dev = vocab(), device()
train_tok, val_tok = lm_tokens("train"), lm_tokens("val")
cfg = gpt.GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384)

loss_series, rows = [], []
n_params = None

for label, lr, clip in CONFIGS:
    seed_all(SEED)
    model = gpt.build(cfg).to(dev)
    n_params = count_params(model)
    opt = make_adamw(model, lr, WD, dev)
    gen = torch.Generator().manual_seed(SEED)
    step_losses, post_norms = [], []

    def next_batch(_step, g=gen):
        return lm_batches(train_tok, BATCH, CTX, g, dev)

    def loss_fn(m, batch):
        _, loss, _ = m(batch[0], batch[1])
        return loss

    def on_step(_step, m, loss, acc_l=step_losses, acc_n=post_norms):
        acc_l.append(float(loss.detach()))
        acc_n.append(grad_norm_now(m))

    hist = fit(model, loss_fn, next_batch, steps=STEPS, lr=lr, warmup=WARMUP, schedule="cosine",
               clip=clip, weight_decay=WD, eval_fn=lambda m: lm_eval(m, val_tok, CTX, device=dev),
               eval_every=STEPS, device=dev, optimizer=opt, on_step=on_step)

    pre_norms = hist["grad_norm"]
    # 只把真正的 NaN/Inf 判为发散，不设人为损失阈值
    div_step = None
    for i, (lv, gn) in enumerate(zip(step_losses, pre_norms)):
        if (not math.isfinite(lv)) or (not math.isfinite(gn)):
            div_step = i + 1
            break

    cut = (div_step - 1) if div_step is not None else len(step_losses)
    loss_series.append({"name": label, "x": list(range(1, cut + 1)), "y": step_losses[:cut]})

    finite_pre = [g for g in pre_norms[:cut] if math.isfinite(g)]
    finite_post = [g for g in post_norms[:cut] if math.isfinite(g)]
    finite_loss = [x for x in step_losses[:cut] if math.isfinite(x)]
    max_pre = f"{max(finite_pre):.2f}" if finite_pre else "inf"
    max_post = f"{max(finite_post):.2f}" if finite_post else "inf"
    max_loss = f"{max(finite_loss):.2f}" if finite_loss else "inf"
    clip_cnt = sum(1 for g in finite_pre if clip is not None and g > clip)
    final_val = hist["val"][-1][1]
    if div_step is not None:
        val_str = f"第 {div_step} 步发散"
    elif math.isfinite(final_val):
        val_str = round(final_val, 3)
    else:
        val_str = "发散"
    rows.append([label, max_pre, max_post, max_loss, val_str])
    print(f"  {label}: 裁剪触发 {clip_cnt}/{cut} 步，最终训练损失 {step_losses[cut-1]:.3f}")

print(f"诗 GPT（{fmt_count(n_params)} 参数，余弦衰减，warmup={WARMUP}，{STEPS} 步）")
print(fmt.table(["配置", "裁剪前范数", "裁剪后范数", "峰值损失", "验证损失"], rows))

rec = Rec(__file__)
rec.curve("loss", "不同学习率与梯度裁剪的训练损失", loss_series,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
          note="13M 诗 GPT，余弦衰减，同初始权重与批序，本机一次运行")
rec.table("spike", "学习率尖峰与梯度裁剪汇总",
          ["配置", "裁剪前范数", "裁剪后范数", "峰值损失", "验证损失"],
          rows, align=["l", "r", "r", "r", "r"])
rec.save()
