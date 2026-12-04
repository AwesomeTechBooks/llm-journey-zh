"""权重衰减对比：AdamW 下 wd = 0、0.1、1.0 的验证损失与 2D 权重范数。"""
from common import fmt, gpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all, train_lm

STEPS = 400
LR = 1e-3
WARMUP = 50
EVAL_EVERY = 40
WDS = [("wd=0", 0.0), ("wd=0.1", 0.1), ("wd=1.0", 1.0)]
SEED = 0


def weight_norm_2d(model):
    seen, sq = set(), 0.0
    for p in model.parameters():
        if p.dim() >= 2 and id(p) not in seen:
            seen.add(id(p))
            sq += float(p.detach().float().pow(2).sum())
    return sq ** 0.5


v, dev = vocab(), device()
train_tok, val_tok = lm_tokens("train"), lm_tokens("val")
cfg = gpt.GPTConfig(vocab=len(v), ctx=128, n_layer=6, n_head=6, d=384)

series, rows = [], []
n_params, init_norm = None, None

for label, wd in WDS:
    seed_all(SEED)
    model = gpt.build(cfg).to(dev)
    n_params = count_params(model)
    if init_norm is None:
        init_norm = weight_norm_2d(model)
    hist = train_lm(model, train_tok, val_tok, steps=STEPS, batch_size=64, lr=LR, warmup=WARMUP,
                    schedule="cosine", min_ratio=0.1, weight_decay=wd, clip=1.0,
                    eval_every=EVAL_EVERY, seed=SEED, device=dev)
    pts = [(s, l) for s, l in hist["val"] if s >= EVAL_EVERY]
    series.append({"name": label, "x": [s for s, _ in pts], "y": [l for _, l in pts]})
    rows.append([label, round(hist["val"][-1][1], 3), f"{weight_norm_2d(model):.2f}"])

print(f"诗 GPT（{fmt_count(n_params)} 参数，初始 2D 权重范数 {init_norm:.2f}，峰值 lr={LR:g}，warmup={WARMUP}，余弦衰减，{STEPS} 步）")
print(fmt.table(["权重衰减", "最终验证损失", "最终 2D 权重范数"], rows))

rec = Rec(__file__)
rec.curve("val_loss", "三档权重衰减的验证集损失", series,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
          note=f"从第 {EVAL_EVERY} 步起绘；13M 诗 GPT，AdamW（峰值 lr={LR:g}，{WARMUP} 步预热+余弦衰减），本机一次运行")
rec.table("final", "三档权重衰减的最终损失与权重范数",
          ["权重衰减", "最终验证损失", "最终 2D 权重范数"],
          rows, align=["l", "r", "r"],
          note=f"初始 2D 权重总 L2 范数 {init_norm:.2f}；训练 {STEPS} 步，同初始权重与批序，本机一次运行")
rec.save()
