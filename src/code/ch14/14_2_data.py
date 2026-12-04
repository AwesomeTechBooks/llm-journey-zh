"""数据受限：同一个 3.4M 诗 GPT 用 10%/25%/50%/100% 训练集各训 800 步。"""
import random

from common.fmt import pct, table
from common.gpt import GPTConfig, build
from common.poems import lm_tokens, lm_tokens_from, load_poems, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_eval, seed_all, train_lm

FRACS = (0.10, 0.25, 0.50, 1.00)
STEPS = 800
EVAL_EVERY = 100
BATCH = 64
CTX = 128
LR = 1e-3
WARMUP = 100

v, dev = vocab(), device()
train_poems = list(load_poems("train"))
random.Random(0).shuffle(train_poems)
val_tokens = lm_tokens("val")
budget_tokens = STEPS * BATCH * CTX

cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=5, n_head=6, d=192)
seed_all(0)
n_params = count_params(build(cfg))
print(f"固定模型：5 层，d=192，6 头，{fmt_count(n_params)} 参数；每份数据各训练 {STEPS} 步（{budget_tokens / 1e6:.2f}M token）")

# ANCHOR: data_loop
rows, val_curves, train_curves = [], {}, {}
for frac in FRACS:
    label = pct(frac, 0)
    sub_poems = train_poems[:int(len(train_poems) * frac)]
    sub_tokens = lm_tokens_from(sub_poems)
    epochs = budget_tokens / len(sub_tokens)

    seed_all(0)
    model = build(cfg).to(dev)
    hist = train_lm(
        model, sub_tokens, val_tokens, steps=STEPS, batch_size=BATCH, lr=LR,
        warmup=WARMUP, schedule="cosine", eval_every=EVAL_EVERY, seed=0,
        device=dev, early_stop=False,
    )
# ANCHOR_END: data_loop
    best_step = hist["best"]["step"]
    best_val = hist["best"]["val"]
    end_val = hist["val"][-1][1]
    # 终点权重上用同一套 lm_eval 测训练集损失，和终点验证损失严格同口径
    end_train = lm_eval(model, sub_tokens, CTX, device=dev)
    gap = end_val - end_train
    val_curves[label] = hist["val"]
    train_curves[label] = hist["train"]
    rows.append([
        label, len(sub_poems), f"{len(sub_tokens) / 1e6:.2f}M", f"{epochs:.1f}",
        best_step, f"{best_val:.3f}", f"{end_val:.3f}", f"{end_train:.3f}", f"{gap:+.3f}",
    ])

cols = ["数据量", "诗数", "训练token", "轮数", "最佳步", "最佳验证", "终点验证", "终点训练", "终点差距"]
print(table(cols, rows, align=["l", "r", "r", "r", "r", "r", "r", "r", "r"]))

rec = Rec(__file__)
rec.curve("data", "不同数据量下的验证集损失（3.4M 模型）",
          [{"name": label, "x": [s for s, _ in c if s >= 200], "y": [l for s, l in c if s >= 200]}
           for label, c in val_curves.items()],
          x={"label": "训练步数"}, y={"label": "验证损失（nat/字）", "min": 4.95, "max": 6.0},
          note=f"同一初值与训练配方，无早停；{STEPS} 步共处理 {budget_tokens / 1e6:.2f}M token（从第 200 步起局部放大，第 0 步初值约 8.73）")
rec.curve("overfit", "10% 与 100% 数据的训练/验证损失对照",
          [{"name": "10% 训练", "x": [s for s, _ in train_curves["10%"] if s >= 200], "y": [l for s, l in train_curves["10%"] if s >= 200]},
           {"name": "10% 验证", "x": [s for s, _ in val_curves["10%"] if s >= 200], "y": [l for s, l in val_curves["10%"] if s >= 200]},
           {"name": "100% 训练", "x": [s for s, _ in train_curves["100%"] if s >= 200], "y": [l for s, l in train_curves["100%"] if s >= 200]},
           {"name": "100% 验证", "x": [s for s, _ in val_curves["100%"] if s >= 200], "y": [l for s, l in val_curves["100%"] if s >= 200]}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）", "min": 4.5, "max": 6.3},
          note="从第 200 步画起；训练损失为相邻 100 步区间均值，验证损失在步末测得")
rec.table("table", "不同训练数据量的损失与过拟合差距", cols, rows,
          align=["l", "r", "r", "r", "r", "r", "r", "r", "r"],
          note="终点训练与终点验证在最终权重上按同口径测得，差距 = 终点验证 − 终点训练")
rec.save()
