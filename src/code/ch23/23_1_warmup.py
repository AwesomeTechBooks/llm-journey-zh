"""预热对比：12 层诗 GPT 在高学习率下预热 0、20、100 步，另加温和学习率 5e-3 对照。"""
import math

import torch

from common import fmt, gpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fit, fmt_count, lm_batches, lm_eval, seed_all

STEPS = 200
BATCH, CTX, WD, CLIP = 64, 128, 0.1, 1.0
SEED = 0

CONFIGS = [
    ("预热 0 步 (2e-2)", 2e-2, 0),
    ("预热 20 步 (2e-2)", 2e-2, 20),
    ("预热 100 步 (2e-2)", 2e-2, 100),
    ("预热 0 步 (5e-3)", 5e-3, 0),
]


def make_adamw(model, lr, wd, dev):
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=(dev == "cuda"),
    )


v, dev = vocab(), device()
train_tok, val_tok = lm_tokens("train"), lm_tokens("val")
cfg = gpt.GPTConfig(vocab=len(v), ctx=CTX, n_layer=12, n_head=6, d=384)

loss_series, norm_series, rows = [], [], []
n_params = None

for label, lr, w in CONFIGS:
    seed_all(SEED)
    model = gpt.build(cfg).to(dev)
    n_params = count_params(model)
    opt = make_adamw(model, lr, WD, dev)
    gen = torch.Generator().manual_seed(SEED)
    step_losses = []

    def next_batch(_step, g=gen):
        return lm_batches(train_tok, BATCH, CTX, g, dev)

    def loss_fn(m, batch):
        _, loss, _ = m(batch[0], batch[1])
        return loss

    def on_step(_step, _m, loss, acc=step_losses):
        acc.append(float(loss.detach()))

    hist = fit(model, loss_fn, next_batch, steps=STEPS, lr=lr, warmup=w, schedule="cosine",
               clip=CLIP, weight_decay=WD, eval_fn=lambda m: lm_eval(m, val_tok, CTX, device=dev),
               eval_every=STEPS, device=dev, optimizer=opt, on_step=on_step)

    norms = hist["grad_norm"]
    cut = len(step_losses)
    for i, (lv, gn) in enumerate(zip(step_losses, norms)):
        if (not math.isfinite(lv)) or (not math.isfinite(gn)) or gn <= 0:
            cut = i
            break

    xs = list(range(1, cut + 1))
    ls = step_losses[:cut]
    gs = norms[:cut]
    step5 = f"{ls[4]:.2f}" if len(ls) >= 5 else "inf"
    max_all = f"{max(gs):.2f}" if gs else "inf"
    max_loss = f"{max(ls):.2f}" if ls else "inf"
    final_val = hist["val"][-1][1]
    val_str = round(final_val, 3) if math.isfinite(final_val) else "发散"
    loss_series.append({"name": label, "x": xs, "y": ls})
    norm_series.append({"name": label, "x": xs, "y": gs})
    rows.append([label, step5, max_loss, max_all, val_str])

print(f"12 层诗 GPT（{fmt_count(n_params)} 参数，Pre-LN，余弦衰减，clip={CLIP}，{STEPS} 步）")
print(fmt.table(["配置", "第 5 步损失", "最大训练损失", "全程最大范数", "最终验证损失"], rows))

rec = Rec(__file__)
rec.curve("loss", "不同预热步数的训练损失", loss_series,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
          note=f"12 层诗 GPT（Pre-LN），余弦衰减，clip={CLIP}，同初始权重与批序，本机一次运行")
rec.curve("grad_norm", "不同预热步数的梯度范数（裁剪前）", norm_series,
          x={"label": "训练步数"},
          y={"label": "梯度范数", "log": True, "ref": [{"y": CLIP, "label": f"clip={CLIP}"}]},
          note="纵轴为对数刻度，记录每步裁剪前的全局梯度 L2 范数")
rec.save()
