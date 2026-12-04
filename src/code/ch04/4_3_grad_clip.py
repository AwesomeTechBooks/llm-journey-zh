# timeout: 240
"""同一个 RNN，学习率 0.05：不裁剪梯度 vs 裁剪到 1.0。"""
import math

from common.poems import vocab
from common.rec import Rec
from common.train import seed_all
from recall import RecallTask, loss_fn, make_model
from common.train import fit

STEPS = 500
LR = 0.05


def run(clip):
    seed_all(0)
    task = RecallTask("train", seed=0)
    model = make_model("rnn", len(vocab()))
    hist = fit(model, loss_fn, lambda step: task.batch(128), STEPS,
               lr=LR, clip=clip, amp=False, eval_every=1)
    return hist


def finite(vals):
    for i, v in enumerate(vals):
        if not math.isfinite(v):
            return vals[:i], i
    return vals, len(vals)


print(f"学习率 {LR}，{STEPS} 步；不裁剪 vs 裁剪到 1.0")
hists = {"不裁剪": run(None), "裁剪到 1.0": run(1.0)}
curves = {}
for name, h in hists.items():
    g, gi = finite(h["grad_norm"])
    loss = [v for _, v in h["train"]]
    loss, li = finite(loss)
    n = min(len(g), len(loss))
    curves[name] = (g[:n], loss[:n], min(gi, li))
    peak = max(g[:n])
    at = g[:n].index(peak) + 1
    print(f"{name}：{n} 步内梯度范数最大 {peak:.3g}（第 {at} 步），"
          f"最后一段损失 {loss[-1]:.3f}" + (f"，第 {min(gi, li)} 步后出现 NaN" if min(gi, li) < STEPS else ""))

rec = Rec(__file__)
series = []
for name, (g, loss, n) in curves.items():
    series.append({"name": f"{name}：梯度范数", "x": list(range(1, len(g) + 1)), "y": g})
    series.append({"name": f"{name}：损失", "x": list(range(1, len(loss) + 1)), "y": loss})
rec.curve("clip", "学习率 0.05 下的梯度范数和损失",
          series, x={"label": "训练步数"}, y={"label": "梯度范数 / 损失（对数）", "log": True},
          note="RNN 延迟回忆，批 128；纵轴是裁剪前的梯度范数和训练损失")
rec.save()
