"""19.2 偏置法 vs 辅助损失：细粒度 32 选 8 上各训练 700 步，另跑一次关掉均衡。"""
import math

import torch

from common.fmt import table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import device, lm_batches, seed_all, train_lm
from moe2 import bias_vectors, build_sequential, make_cfg, route_stats

STEPS = 700
EVAL_EVERY = 100
LOG_EVERY = 10
LR = 1e-3
EXPERTS = 32

v, dev = vocab(), device()
train_tok = lm_tokens("train")
val_tok = lm_tokens("val")
g = torch.Generator().manual_seed(9999)
val_x, val_y = lm_batches(val_tok, 64, 128, g, dev)


def val_load(model):
    """曲线和最终表都用同一个固定验证批，避免训练批/最后一个验证批混用。"""
    was = model.training
    model.eval()
    with torch.no_grad():
        model(val_x, val_y)
    st = route_stats(model)
    model.train(was)
    return st

specs = [
    ("偏置法（bias）", "bias"),
    ("辅助损失（aux）", "aux"),
    ("无均衡（none）", "none"),
]
models = build_sequential(
    [make_cfg(len(v), EXPERTS, 8, 0.125, balance=b) for _, b in specs],
    seed=42, device=dev,
)

results = []
for (label, mode), model in zip(specs, models):
    seed_all(0)
    xs, max_load, ent = [], [], []

    def on_step(step, mod, _loss, xs=xs, max_load=max_load, ent=ent):
        if step % LOG_EVERY == 0 or step == STEPS - 1:
            st = val_load(mod)
            xs.append(step + 1)
            max_load.append(st["max_mean"] * EXPERTS)
            ent.append(st["entropy"])

    hist = train_lm(model, train_tok, val_tok, steps=STEPS, lr=LR, warmup=100,
                    eval_every=EVAL_EVERY, seed=0, device=dev, on_step=on_step)
    results.append({
        "label": label, "mode": mode, "hist": hist, "xs": xs,
        "max_load": max_load, "ent": ent, "load": val_load(model),
    })

bias = bias_vectors(models[0])
rows = []
for r in results:
    rows.append([
        r["label"],
        round(r["hist"]["best"]["val"], 3),
        round(r["hist"]["val"][-1][1], 3),
        f"{r['load']['max_mean'] * EXPERTS:.2f}",
        round(r["load"]["entropy"], 3),
    ])
header = ["均衡方式", "最好验证损失", "最终验证损失", "最大负载/均匀", "负载熵(nat)"]
print(f"32 专家 top-8，训练 {STEPS} 步；均匀时单专家份额 1/32，最大负载/均匀 = 1.00，熵 {math.log(EXPERTS):.3f}")
print(table(header, rows, align=["l", "r", "r", "r", "r"]))

v = [r["hist"]["val"][-1][1] for r in results]
print(f"损失差：bias − aux {v[0] - v[1]:+.3f}；bias − none {v[0] - v[2]:+.3f} nat")
print(f"熵差：none 比 bias 低 {results[0]['load']['entropy'] - results[2]['load']['entropy']:.3f} nat")

print("\n验证损失轨迹（纯语言模型损失，不含辅助损失）：")
val_steps = [s for s, _ in results[0]["hist"]["val"]]
val_rows = [[r["label"]] + [f"{y:.3f}" for _, y in r["hist"]["val"]] for r in results]
print(table(["方式"] + [f"步{s}" for s in val_steps], val_rows, align=["l"] + ["r"] * len(val_steps)))

bias_rows = [[f"E{e}"] + [f"{bias[L][e]:.3f}" for L in range(len(bias))] for e in range(len(bias[0]))]
print("\n偏置法训练结束后的 route_bias（每个专家一行，6 层各一列）：")
print(table(["专家"] + [f"第 {L + 1} 层" for L in range(len(bias))], bias_rows,
            align=["l"] + ["r"] * len(bias)))

steps = [s for s in val_steps if s > 0]
rec = Rec(__file__)
rec.curve(
    "max_load", "训练过程中最大专家的路由份额（相对均匀）",
    [{"name": r["label"], "x": r["xs"], "y": r["max_load"]} for r in results],
    x={"label": "训练步数"}, y={"label": "最大份额 / 均匀份额", "log": True, "min": 0.8,
                              "ref": [{"y": 1.0, "label": "完全均匀"}]},
    note=f"{EXPERTS} 专家 top-8，每 {LOG_EVERY} 步记录 6 层平均；1.00 表示每个专家分到相同份额",
)
rec.curve(
    "lm_loss", "验证集上的纯语言模型损失",
    [{"name": r["label"], "x": steps, "y": [y for s, y in r["hist"]["val"] if s > 0]} for r in results],
    x={"label": "训练步数"}, y={"label": "验证交叉熵（nat/字）"},
    note=f"不含辅助损失项；每 {EVAL_EVERY} 步在同一批验证窗口上测一次",
)
rec.heat(
    "bias", "偏置法训练 700 步后的 route_bias",
    [{
        "name": "偏置法",
        "rows": [f"第 {L + 1} 层" for L in range(len(bias))],
        "cols": [f"E{e}" for e in range(len(bias[0]))],
        "values": bias,
    }],
    row_label="层", col_label="专家", diverging=True, range=[-0.08, 0.08],
    note="偏置只加在 top-k 选择上，不参与加权；每步按负载符号加减 0.001",
)
rec.save()
