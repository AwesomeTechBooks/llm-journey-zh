# timeout: 900
"""6 层与 12 层诗 GPT 上对比 Pre-LN 与 Post-LN（无预热、较高学习率），12 层另附 Post-LN+预热对照。"""
import math
import torch

from common.fmt import table
from common.gpt import GPTConfig, build
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fit, fmt_count, lm_batches, lm_eval, seed_all

STEPS = 400
EVAL_EVERY = 50
BATCH_SIZE = 64
LR = 3e-3
CTX = 128
DEPTHS = (6, 12)

v, dev = vocab(), device()
train_tokens = lm_tokens("train")
val_tokens = lm_tokens("val")

# 每个深度先建一份 Pre-LN 初值，保证同深度的 Pre/Post 两组共有层权重完全一致
inits = {}
for n_layer in DEPTHS:
    seed_all(0)
    m = build(GPTConfig(vocab=len(v), ctx=CTX, n_layer=n_layer, n_head=6, d=384, prenorm=True))
    inits[n_layer] = {k: val.clone() for k, val in m.state_dict().items()}
    del m

RUNS = [
    (6, "6 层 Pre-LN", True, 0),
    (6, "6 层 Post-LN", False, 0),
    (12, "12 层 Pre-LN", True, 0),
    (12, "12 层 Post-LN", False, 0),
    (12, "12 层 Post-LN (预热 100 步)", False, 100),
]


def run_one(label, n_layer, prenorm, warmup):
    seed_all(0)
    cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=n_layer, n_head=6, d=384, prenorm=prenorm)
    model = build(cfg)
    model.load_state_dict({k: val for k, val in inits[n_layer].items() if k in model.state_dict()}, strict=False)
    model = model.to(dev)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95), fused=dev == "cuda")
    gen = torch.Generator().manual_seed(0)
    step_loss = []

    def loss_fn(m, batch):
        x, y = batch
        _, loss, _ = m(x, y)
        return loss

    def next_batch(_step):
        return lm_batches(train_tokens, BATCH_SIZE, CTX, gen, dev)

    def eval_fn(m):
        return lm_eval(m, val_tokens, CTX, device=dev)

    def on_step(_step, _m, loss):
        step_loss.append(float(loss.detach()))

    hist = fit(model, loss_fn, next_batch, steps=STEPS, lr=LR, warmup=warmup, schedule="cosine",
               clip=1.0, eval_fn=eval_fn, eval_every=EVAL_EVERY, device=dev, optimizer=opt, on_step=on_step)
    return model, hist, step_loss


print(f"配置：6 层与 12 层，d=384，6 头，ctx={CTX}，{STEPS} 步，lr={LR:g}")
loss_series, grad_series, rows = [], [], []
for n_layer, label, prenorm, warmup in RUNS:
    model, hist, step_loss = run_one(label, n_layer, prenorm, warmup)
    norms = hist["grad_norm"]
    early_max = max(norms[:50])
    peak_step = norms.index(max(norms)) + 1
    peak_val = max(norms)
    # 统计训练损失反弹超过 0.5 nat 的次数（或 NaN）；这不是梯度尖峰
    spikes = [i + 1 for i in range(1, len(step_loss))
              if math.isnan(step_loss[i]) or step_loss[i] - step_loss[i - 1] > 0.5]
    final_val = hist["val"][-1][1]
    rows.append([label, fmt_count(count_params(model)), f"{early_max:.2f}",
                 f"{peak_val:.2f} (步{peak_step})", len(spikes), round(final_val, 3)])

    # 损失每 2 步抽点；梯度逐步记录，正文引用的峰值在图上能看到
    xs_l, ys_l = [], []
    for i, l in enumerate(step_loss):
        if i % 2 == 0 and math.isfinite(l):
            xs_l.append(i + 1)
            ys_l.append(l)
    loss_line = {"name": label, "x": xs_l, "y": ys_l}
    if warmup:
        loss_line["dash"] = True
    loss_series.append(loss_line)

    xs_g, ys_g = [], []
    for i, g in enumerate(norms):
        if math.isfinite(g) and g > 0:
            xs_g.append(i + 1)
            ys_g.append(g)
    grad_line = {"name": label, "x": xs_g, "y": ys_g}
    if warmup:
        grad_line["dash"] = True
    grad_series.append(grad_line)
    print(f"  {label}: 前50步最大梯度范数={early_max:.2f}，全局峰值={peak_val:.2f}@步{peak_step}，"
          f"损失反弹步={spikes[:8]}，最终验证损失={final_val:.3f}")

print("\n" + table(["配置", "参数", "前50步最大梯度", "峰值梯度", "损失反弹(>0.5 nat)", "最终验证损失"],
                   rows, align=["l", "r", "r", "r", "r", "r"]))

rec = Rec(__file__)
rec.curve("loss", f"6 层与 12 层模型的训练损失（lr={LR:g}）", loss_series,
          x={"label": "训练步数"}, y={"label": "训练交叉熵（nat/字）"},
          note="同深度两组使用完全相同的初始层权重与训练批次；每 2 步一个点，虚线是预热组")
rec.curve("grad_norm", "6 层与 12 层模型的裁剪前梯度范数", grad_series,
          x={"label": "训练步数"}, y={"label": "梯度 L2 范数", "log": True, "max": 20},
          note="纵轴为对数刻度（上限 20）；每步记录；记录 clip_grad_norm_ 裁剪前的原始梯度范数")
rec.save()
