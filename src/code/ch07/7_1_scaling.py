# timeout: 600
"""除以 √d：训练两个一层自注意力语言模型，一个缩放、一个不缩放。

同时量三样东西：验证损失、注意力熵（softmax 有多尖）、q/k 权重范数（模型有没有自己缩小打分）。
两种设置各跑 3 个种子，每次在 build 前重置同一个种子，让两组的初值一致；再补一个随机 Q/K 的探针。
"""
import statistics

import torch

from attention import entropy, qk_norm, synth_entropy
from common.fmt import table
from common.gpt import GPTConfig, build
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_batches, lm_eval, seed_all, train_lm

STEPS = 800
D, H, CTX = 192, 3, 128                 # 每个头的维度 hd = 192 / 3 = 64
BATCH = 64
SEEDS = [0, 1, 2]

v, dev = vocab(), device()
train_tokens, val_tokens = lm_tokens("train"), lm_tokens("val")
print(f"训练语料 {len(train_tokens) / 1e6:.1f}M 字，验证 {len(val_tokens) / 1e4:.1f} 万字")


def make(scale, seed):
    """同一个种子下，缩放和不缩放的模型拿到同样的初始参数。"""
    seed_all(seed)
    cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=1, n_head=H, d=D, attn_scale=scale)
    return build(cfg).to(dev)


@torch.no_grad()
def attn_entropy(model, windows=4):
    """固定几批验证窗口，平均每一行注意力的熵；跳过最前面 16 个位置（候选太少）。"""
    model.eval()
    g = torch.Generator().manual_seed(1234)
    vals = []
    for _ in range(windows):
        x, _ = lm_batches(val_tokens, BATCH, CTX, g, dev)
        _, _, atts = model(x, return_attn=True)
        vals.append(float(entropy(atts[0], start=16)))
    model.train()
    return sum(vals) / len(vals)


def avg_curve(curves):
    """几条同 x 的曲线逐点平均。"""
    xs = [s for s, _ in curves[0]]
    return xs, [sum(c[i][1] for c in curves) / len(curves) for i in range(len(xs))]


runs = {"除以 √d": [], "不除 √d": []}
curves = {"除以 √d": [], "不除 √d": []}
norms = {"除以 √d": [], "不除 √d": []}
for seed in SEEDS:
    for scale in (True, False):
        name = "除以 √d" if scale else "不除 √d"
        model = make(scale, seed)
        curve = []

        def on_step(step, m, loss, curve=curve):
            if step % 50 == 0:
                curve.append((step, float(qk_norm(m))))

        hist = train_lm(model, train_tokens, val_tokens, steps=STEPS, batch_size=BATCH,
                        lr=1e-3, eval_every=200, on_step=on_step)
        curve.append((STEPS, float(qk_norm(model))))
        val = lm_eval(model, val_tokens, CTX)
        ent = attn_entropy(model)
        nrm = float(qk_norm(model))
        runs[name].append({"seed": seed, "params": count_params(model), "val": val,
                           "entropy": ent, "norm": nrm})
        curves[name].append(hist["val"])
        norms[name].append(curve)
        print(f"种子 {seed}  {name}：验证损失 {val:.3f}，注意力熵 {ent:.3f} nat，q/k 范数 {nrm:.2f}")

rows = []
for name, rs in runs.items():
    for r in rs:
        rows.append([name, r["seed"], fmt_count(r["params"]), r["val"], r["entropy"], r["norm"]])
print(table(["模型", "种子", "参数量", "验证损失", "注意力熵", "q/k 范数"], rows))

summary = []
for name, rs in runs.items():
    vals = [r["val"] for r in rs]
    ents = [r["entropy"] for r in rs]
    nrms = [r["norm"] for r in rs]
    summary.append([name, f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}",
                    f"{statistics.mean(ents):.3f} ± {statistics.stdev(ents):.3f}",
                    f"{statistics.mean(nrms):.3f} ± {statistics.stdev(nrms):.3f}"])
print("三次种子的均值和标准差（两种设置每次用同一初值）")
print(table(["设置", "验证损失", "注意力熵", "q/k 范数"], summary))

# 随机 Q/K 探针：每个元素 N(0,1)，T=128，softmax 熵随每个头的维度 d 变化
DIMS = [16, 32, 64, 128, 256, 512]
synth = {"除以 √d": [synth_entropy(d, scale=True) for d in DIMS],
         "不除 √d": [synth_entropy(d, scale=False) for d in DIMS]}
print("随机 Q/K 的 softmax 熵（nat，T=128，20 次平均）")
print(table(["每个头的维度 d", "除以 √d", "不除 √d"],
            [[d, synth["除以 √d"][i], synth["不除 √d"][i]] for i, d in enumerate(DIMS)]))

rec = Rec(__file__)
rec.curve("loss", "验证集损失（3 个种子的平均）",
          [{"name": name, "x": avg_curve(pts)[0], "y": avg_curve(pts)[1]} for name, pts in curves.items()],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"})
rec.bar("entropy", "训练后的平均注意力熵（3 个种子的平均）",
        list(runs), [{"name": "注意力熵", "values": [statistics.mean([r["entropy"] for r in rs])
                                                     for rs in runs.values()]}],
        y={"label": "熵（nat）", "min": 0}, note="验证集固定窗口，只统计第 16 个位置以后；3 个种子平均")
rec.curve("qk_norm", "q、k 权重矩阵的范数（3 个种子的平均）",
          [{"name": name, "x": avg_curve(pts)[0], "y": avg_curve(pts)[1]} for name, pts in norms.items()],
          x={"label": "训练步数"}, y={"label": "Frobenius 范数"})
rec.curve("synth", "随机 Q/K 的 softmax 熵随维度的变化",
          [{"name": name, "x": DIMS, "y": vals} for name, vals in synth.items()],
          x={"label": "每个头的维度 d", "log": True}, y={"label": "熵（nat）", "min": 0},
          note="Q、K 的每个元素取 N(0,1)，T=128，20 次平均")
rec.table("seeds", "三个种子的逐次结果",
          ["设置", "种子", "参数量", "验证损失", "注意力熵", "q/k 范数"], rows, align=["l", "r", "r", "r", "r", "r"])
rec.save()
