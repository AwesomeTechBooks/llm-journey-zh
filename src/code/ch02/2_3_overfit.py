"""同一结构、同样 1000 步：全量训练集 vs 只留 1%，看训练和验证损失什么时候分叉。"""
from common.fmt import table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import device
from mlp import train_mlp

STEPS = 1000
v, dev = vocab(), device()
V = len(v)
train_all, val_tokens = lm_tokens("train"), lm_tokens("val")
start = len(train_all) // 3
train_1pct = train_all[start:start + len(train_all) // 100]
print(f"全量 {len(train_all):,} 个字位；1% 是其中连续的一段，{len(train_1pct):,} 个字位")

rows, curves = [], []
for name, tokens in (("全量", train_all), ("1%", train_1pct)):
    model, hist = train_mlp(tokens, val_tokens, 8, STEPS, V, seed=0, device=dev)
    best = min(hist["val"], key=lambda kv: kv[1])
    seen = STEPS * 512 / len(tokens)
    rows.append([name, f"{seen:.1f}", f"{hist['train'][-1][1]:.3f}", f"{best[1]:.3f}"])
    curves.append((name, hist))

print("\n两种训练集各跑 1000 步")
print(table(["数据", "相当于看了几遍", "训练损失（末 100 步）", "最好验证损失"], rows))

rec = Rec(__file__)
rec.table("summary", "全量和 1% 数据的训练结果",
          ["数据", "相当于看了几遍", "训练损失（末 100 步）", "最好验证损失"], rows,
          align=["l", "r", "r", "r"],
          note="训练损失是最后 100 步的平均；验证集固定 20 批窗口")
rec.curve("overfit", "全量和 1% 数据的训练/验证损失", [
    {"name": f"{name} 训练", "x": [s for s, _ in h["train"]], "y": [l for _, l in h["train"]]}
    for name, h in curves
] + [
    {"name": f"{name} 验证", "x": [s for s, _ in h["val"]], "y": [l for _, l in h["val"]]}
    for name, h in curves
], x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）"},
    note="同一结构、同一批验证窗口；训练损失从第 100 步起，验证从第 0 步起；1% 是训练集里连续的一段")
rec.save()
