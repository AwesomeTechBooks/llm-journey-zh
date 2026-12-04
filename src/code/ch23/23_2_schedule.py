"""学习率衰减对比：恒定（constant）、余弦（cosine）与 WSD 三种计划。"""
from common import fmt, gpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all, train_lm

STEPS = 1100
LR = 1e-3
WARMUP = 100
EVAL_EVERY = 50
SEED = 0

SCHEDULES = [
    ("constant", "恒定（不衰减）"),
    ("cosine", "余弦衰减"),
    ("wsd", "WSD（末 20% 线性降）"),
]

v, dev = vocab(), device()
train_tok, val_tok = lm_tokens("train"), lm_tokens("val")
cfg = gpt.GPTConfig(vocab=len(v), ctx=128, n_layer=6, n_head=6, d=384)

series, rows = [], []
n_params = None

for sched, label in SCHEDULES:
    seed_all(SEED)
    model = gpt.build(cfg).to(dev)
    n_params = count_params(model)
    step_losses = []

    def on_step(_step, m, loss, acc=step_losses):
        acc.append(float(getattr(m, "last_lm_loss", loss).detach()))

    hist = train_lm(model, train_tok, val_tok, steps=STEPS, batch_size=64, lr=LR, warmup=WARMUP,
                    schedule=sched, min_ratio=0.1, weight_decay=0.1, clip=1.0,
                    eval_every=EVAL_EVERY, seed=SEED, device=dev, on_step=on_step)

    final_val = hist["val"][-1][1]
    best_val = hist["best"]["val"]
    tail_mean = sum(step_losses[-100:]) / 100
    pts = [(s, l) for s, l in hist["val"] if s >= WARMUP]
    series.append({"name": label, "x": [s for s, _ in pts], "y": [l for _, l in pts]})
    rows.append([label, round(final_val, 3), round(best_val, 3), round(tail_mean, 3), f"{hist['seconds']:.1f}"])

print(f"诗 GPT（{fmt_count(n_params)} 参数，lr={LR:g}，warmup={WARMUP}，{STEPS} 步）")
print(fmt.table(["学习率计划", "最终验证损失", "最好验证损失", "最后 100 步训练均值", "耗时(s)"], rows))

wsd_start = int(STEPS * 0.8)
rec = Rec(__file__)
rec.curve("val_loss", "三种学习率计划的验证集损失", series,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
          marks=[{"x": wsd_start, "label": f"WSD 衰减 ({wsd_start})"}],
          note=f"从第 {WARMUP} 步（预热结束）起绘，前 {WARMUP} 步三组完全重合；13M 诗 GPT，峰值 lr={LR:g}，衰减终点 0.1×lr，本机一次运行")
rec.table("final", "三种学习率计划的最终损失对比",
          ["学习率计划", "最终验证损失", "最好验证损失", "最后 100 步训练均值"],
          [r[:4] for r in rows], align=["l", "r", "r", "r"])
rec.save()
