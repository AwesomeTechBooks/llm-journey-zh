# timeout: 900
"""深了会坏：8 层模型分别去掉残差、去掉归一化，看损失和逐层梯度。"""
import math

import torch

from common.fmt import table
from common.gpt import GPT, GPTConfig
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_eval, seed_all, train_lm

STEPS, CTX, BATCH, D, LAYERS, HEADS = 600, 128, 64, 256, 8, 4
GRAD_STEP = 50
VERSIONS = [
    ("正常", dict(residual=True, norm="layer")),
    ("无残差", dict(residual=False, norm="layer")),
    ("无归一化", dict(residual=True, norm="none")),
]


def block_grad_norms(model):
    """每一层的参数梯度合起来算一个 L2 范数。"""
    out = []
    for blk in model.blocks:
        s = 0.0
        for p in blk.parameters():
            if p.grad is not None:
                s += float(p.grad.detach().float().pow(2).sum())
        out.append(math.sqrt(s))
    return out


def finite(x):
    return isinstance(x, float) and math.isfinite(x)


v, dev = vocab(), device()
train_tok, val_tok = lm_tokens("train"), lm_tokens("val")
print(f"8 层、d={D}、{HEADS} 个头、前馈 4 倍；每版 {STEPS} 步，批 {BATCH}×{CTX}\n")

results, runs = {}, {}
for name, flags in VERSIONS:
    seed_all(0)
    model = GPT(GPTConfig(vocab=len(v), ctx=CTX, n_layer=LAYERS, n_head=HEADS, d=D, **flags)).to(dev)
    caps = {}

    def on_step(step, m, loss, caps=caps):
        if step < 100 and (step + 1) % 10 == 0:
            caps[step + 1] = block_grad_norms(m)

    hist = train_lm(model, train_tok, val_tok, steps=STEPS, batch_size=BATCH, lr=1e-3,
                    warmup=100, eval_every=50, seed=0, device=dev, clip=None, on_step=on_step)
    val = lm_eval(model, val_tok, CTX, device=dev)
    runs[name] = (model, hist, caps)
    results[name] = val
    tail = f"，验证损失 {val:.3f}" if finite(val) else "，验证损失 NaN（发散了）"
    print(f"{name}：参数 {fmt_count(count_params(model))}，{hist['seconds']:.0f} 秒，"
          f"最好第 {hist['best']['step']} 步（{hist['best']['val']:.3f}）{tail}")

print("\n验证损失")
print(table(["版本", "验证损失", "最好一步", "参数量"],
            [[name, f"{results[name]:.3f}" if finite(results[name]) else "NaN",
              runs[name][1]["best"]["step"], fmt_count(count_params(runs[name][0]))]
             for name, _ in VERSIONS]))

# 第 50 步（1 起）的逐层梯度范数；若已经出现 NaN，退到最近一个全部有限的记录
gstep = GRAD_STEP
while gstep > 10 and not all(finite(x) for x in runs["无归一化"][2].get(gstep, [float("nan")] * LAYERS)):
    gstep -= 10
grads = {name: runs[name][2][gstep] for name, _ in VERSIONS}
print(f"\n逐层梯度范数（第 {gstep} 步，裁剪前，log10）")
print(table(["层"] + [name for name, _ in VERSIONS],
            [[f"第 {i + 1} 层"] + [f"{math.log10(max(grads[name][i], 1e-30)):.2f}" for name, _ in VERSIONS]
             for i in range(LAYERS)]))

# 曲线在第一个非有限值或大尖峰前截断，录制器不收 NaN
loss_series, cut = [], {}
for name, _ in VERSIONS:
    pts = []
    for s, y in runs[name][1]["val"]:
        if not math.isfinite(y) or y > 1e3:
            cut[name] = s
            break
        pts.append((s, y))
    loss_series.append({"name": name, "x": [s for s, _ in pts], "y": [y for _, y in pts]})
if cut:
    print("\n曲线截断：" + "，".join(f"{k} 第 {s} 步" for k, s in cut.items()))

rec = Rec(__file__)
rec.curve("loss", "8 层模型的验证集损失", loss_series,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）"},
          note="残差和归一化的消融；每 50 步在同一批验证窗口上算一次")
rec.curve("grad", f"第 {gstep} 步的逐层梯度范数",
         [{"name": name, "x": list(range(1, LAYERS + 1)),
           "y": [max(v, 1e-30) for v in grads[name]]} for name, _ in VERSIONS],
         x={"label": "层"}, y={"label": "梯度范数（对数刻度）", "log": True},
         note="裁剪前的 L2 范数；纵轴对数刻度，线越高梯度越大")
rec.save()
