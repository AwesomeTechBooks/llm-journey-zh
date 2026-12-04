"""三种位置编码对照：learned（可学习表）、sin（正弦）、RoPE（旋转）。

除位置编码外，三组共享逐项相同的初始参数、同一批数据与同一套训练配方。
"""
import torch

from common import fmt, gpt, poems, train
from common.paths import ckpt
from common.rec import Rec

KINDS = [
    ("learned", "learned（可学习）"),
    ("sin", "sin（正弦）"),
    ("rope", "RoPE（旋转）"),
]
STEPS = 1200
EVAL_EVERY = 120
WARMUP = 100
BATCH = 64
LR = 1e-3
CTX = 128

dev = train.device()
v = poems.vocab()
train_toks = poems.lm_tokens("train")
val_toks = poems.lm_tokens("val")

base_kw = dict(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384)
print(f"配置：6 层，d=384，6 头，ctx={CTX}，batch={BATCH}，{STEPS} 步，lr={LR}，warmup={WARMUP}")

# 先建 learned 版并抽出共有参数初值，保证三组除位置编码外初始权重逐项相同
train.seed_all(0)
learned_init = gpt.build(base_kw, pos="learned")
shared_init = {k: p.detach().clone() for k, p in learned_init.state_dict().items() if not k.startswith("pos.")}

# 短暂预热 GPU，消除第一组实验包含 CUDA 内核编译时间的冷启动偏差
if dev == "cuda":
    _warm = gpt.build(base_kw, pos="learned").to(dev)
    _x, _y = train.lm_batches(train_toks, BATCH, CTX, gen=torch.Generator().manual_seed(99), device=dev)
    for _ in range(3):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _loss, _ = _warm(_x, _y)
        _loss.backward()
    del _warm, _x, _y, _loss
    torch.cuda.synchronize()

rows, series = [], []
for kind, label in KINDS:
    train.seed_all(0)
    if kind == "learned":
        model = learned_init.to(dev)
    else:
        model = gpt.build(base_kw, pos=kind).to(dev)
        model.load_state_dict(shared_init, strict=False)

    total_p = train.count_params(model)
    pos_p = model.pos.weight.numel() if kind == "learned" else 0
    hist = train.train_lm(model, train_toks, val_toks, steps=STEPS, batch_size=BATCH,
                          lr=LR, warmup=WARMUP, eval_every=EVAL_EVERY, seed=0, device=dev)
    ms = hist["seconds"] / STEPS * 1000
    last_val = hist["val"][-1][1]
    best_val = hist["best"]["val"]
    rows.append([label, train.fmt_count(total_p), f"{pos_p:,}", round(last_val, 3), round(best_val, 3), f"{ms:.1f}"])

    # 跳过第 0 步（随机初始化约 8.7），让三条曲线在有效区间内拉开对比
    pts = [(s, l) for s, l in hist["val"] if s > 0]
    series.append({"name": label, "x": [s for s, _ in pts], "y": [l for _, l in pts]})

    gpt.save(model, ckpt(f"ch16/pos_{kind}.pt"), val_curve=hist["val"])

print(fmt.table(["位置编码", "总参数", "位置参数", "末步验证损失", "最好验证损失", "每步(ms)"],
                rows, align=["l", "r", "r", "r", "r", "r"]))
print(f"精确参数：learned={train.count_params(learned_init):,}，sin/RoPE={train.count_params(learned_init) - CTX * 384:,}")

rec = Rec(__file__)
rec.table("summary", "三种位置编码在窗口内的训练结果",
          ["位置编码", "位置参数", "验证损失", "每步(ms)"],
          [[r[0], r[2], r[3], r[5]] for r in rows], align=["l", "r", "r", "r"],
          note=f"三组共享除位置编码外的初值与训练批次，各训 {STEPS} 步（ctx={CTX}）")
rec.curve("val_loss", "窗口内验证集损失随步数变化", series,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）"},
          note="第 0 步随机初始化约 8.7 未画入；每组同种子同批次")
rec.save()
