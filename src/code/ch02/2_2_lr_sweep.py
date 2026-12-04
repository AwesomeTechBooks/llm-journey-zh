"""同一结构、三个学习率各 400 步：看损失怎么走，会不会出现 NaN。"""
import math

from common.fmt import table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import device
from mlp import train_mlp

LRS = [1e-3, 1e-2, 1.0]
NAMES = ["1e-3", "1e-2", "1.0"]
STEPS = 400

v, dev = vocab(), device()
V = len(v)
train_tokens, val_tokens = lm_tokens("train"), lm_tokens("val")
print(f"字表 {V:,}；每个学习率各 {STEPS} 步，同一初始化，批 64 段（512 个字位）")

rows, series = [], []
for name, lr in zip(NAMES, LRS):
    losses = []

    def on_step(step, model, loss, losses=losses):
        losses.append(float(loss.detach()))

    model, hist = train_mlp(train_tokens, val_tokens, 8, STEPS, V, lr=lr, seed=0, device=dev,
                            schedule="constant", warmup=0, eval_every=STEPS + 1, on_step=on_step)
    bad = next((i + 1 for i, x in enumerate(losses) if not math.isfinite(x)), None)
    last = (bad - 1) if bad else len(losses)
    keep = [(i + 1, losses[i]) for i in range(last)]
    series.append({"name": name, "x": [s for s, _ in keep], "y": [l for _, l in keep]})

    def at(k):
        return f"{losses[k - 1]:.3f}" if k <= len(losses) and math.isfinite(losses[k - 1]) else "—"

    if bad:
        tail = f"{losses[last - 1]:.3f}" if last else "—"
        print(f"学习率 {name}：第 {bad} 步开始 NaN，最后有限损失 {tail}")
    else:
        print(f"学习率 {name}：没有 NaN，第 {STEPS} 步损失 {losses[-1]:.3f}")
    rows.append([name, at(10), at(100), at(last) if last else "—"])

print()
print(table(["学习率", "第 10 步", "第 100 步", "第 400 步"], rows))

rec = Rec(__file__)
rec.curve("lr", "三个学习率的训练损失", series,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）", "log": True},
          note="纵轴为对数刻度；同一初始化、同一批数据顺序；三个学习率各 400 步")
rec.table("summary", "三个学习率 400 步的损失", ["学习率", "第 10 步", "第 100 步", "第 400 步"],
          rows, align=["l", "r", "r", "r"], note="损失单位 nat/字；每步训练批次的交叉熵；三个学习率各 400 步")
rec.save()
