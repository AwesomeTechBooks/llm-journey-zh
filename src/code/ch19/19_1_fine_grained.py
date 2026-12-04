"""19.1 细粒度与共享专家：粗 8 选 2、细 32 选 8、细+共享，各训练 700 步。"""
import math

import torch

from common.fmt import table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import device, fmt_count, lm_batches, seed_all, train_lm
from moe2 import build_sequential, combos, make_cfg, param_stats, route_stats

STEPS = 700
EVAL_EVERY = 100
LR = 1e-3

v, dev = vocab(), device()
train_tok = lm_tokens("train")
val_tok = lm_tokens("val")
g = torch.Generator().manual_seed(9999)
val_x, val_y = lm_batches(val_tok, 64, 128, g, dev)


def val_load(model):
    """固定一个验证批上的负载，避免拿最后一个验证批和训练批混着比。"""
    was = model.training
    model.eval()
    with torch.no_grad():
        model(val_x, val_y)
    st = route_stats(model)
    model.train(was)
    return st

# 粗：8 个专家各 192 维；细：32 个专家各 48 维。8×192 = 32×48 = 1536，总参数和激活量对齐。
specs = [
    ("粗：8 专家 top-2", 8, 2, 0.5, 0),
    ("细：32 专家 top-8", 32, 8, 0.125, 0),
    ("细：32 专家 top-7", 32, 7, 0.125, 0),
    ("细 top-7 + 共享专家", 32, 7, 0.125, 1),
]
models = build_sequential([make_cfg(len(v), e, k, m, shared=s) for _, e, k, m, s in specs],
                          seed=42, device=dev)

results = []
for (label, e, k, _m, _s), model in zip(specs, models):
    seed_all(0)
    hist = train_lm(model, train_tok, val_tok, steps=STEPS, lr=LR, warmup=100,
                    eval_every=EVAL_EVERY, seed=0, device=dev)
    st = param_stats(model)
    load = val_load(model)
    results.append({
        "label": label, "hist": hist, "params": st, "load": load,
        "combos": combos(e, k), "uniform": 1.0 / e,
    })

print(f"四种配置各训练 {STEPS} 步；专家组合数：C(8,2)={combos(8, 2)}，C(32,8)={combos(32, 8)}，C(32,7)={combos(32, 7)}")
rows = []
for r in results:
    rows.append([
        r["label"],
        fmt_count(r["params"]["total"]),
        fmt_count(r["params"]["active"]),
        f"{r['combos']:,}",
        round(r["hist"]["val"][-1][1], 3),
        f"{r['load']['max_mean'] * (1 / r['uniform']):.2f}",
    ])
header = ["配置", "总参数", "激活参数", "专家组合数", "验证损失 (nat/字)", "最大负载/均匀"]
print(table(header, rows, align=["l", "r", "r", "r", "r", "r"]))
extra = results[3]["params"]["total"] - results[2]["params"]["total"]
extra_active = results[3]["params"]["active"] - results[2]["params"]["active"]
print(f"最后一组比 top-7 对照多 {extra / 1e6:.2f}M 参数（就是那个共享专家）；路由都选 7 个，但共享专家每个字都过，激活参数也多 {extra_active / 1e6:.2f}M")
d_act = results[3]["params"]["active"] - results[0]["params"]["active"]
print(f"共享组比粗配多 {d_act / 1e6:.2f}M 激活参数（{results[3]['params']['active'] / 1e6:.2f}M 对 {results[0]['params']['active'] / 1e6:.2f}M）")
v = [r["hist"]["val"][-1][1] for r in results]
print(f"验证损失差：细 top-8 − 粗 {v[1] - v[0]:+.3f}；top-7 − 粗 {v[2] - v[0]:+.3f}；"
      f"top-7 − 细 top-8 {v[2] - v[1]:+.3f}；共享 − top-7 {v[3] - v[2]:+.3f}；共享 − 粗 {v[3] - v[0]:+.3f} nat")

print("\n每层最大专家份额（均匀 = 1/E）：")
load_rows = []
for i, r in enumerate(results):
    E = round(1 / r["uniform"])
    load_rows.append([r["label"]] + [f"{x * E:.2f}" for x in r["load"]["per_layer_max"]])
print(table(["配置"] + [f"第 {L + 1} 层" for L in range(len(load_rows[0]) - 1)],
            load_rows, align=["l"] + ["r"] * (len(load_rows[0]) - 1)))

steps = [s for s, _ in results[0]["hist"]["val"] if s > 0]
rec = Rec(__file__)
rec.table("variants", "四种配置的参数、组合数与验证损失", header, rows,
          align=["l", "r", "r", "r", "r", "r"],
          note=f"同初值、同批次、同配方各训 {STEPS} 步；最大负载是 6 层平均，除以均匀份额 1/E")
rec.curve(
    "val_loss", "四种配置的验证损失",
    [{"name": r["label"], "x": steps, "y": [y for s, y in r["hist"]["val"] if s > 0]} for r in results],
    x={"label": "训练步数"}, y={"label": "验证交叉熵（nat/字）"},
    note=f"从第 {EVAL_EVERY} 步起画（第 0 步约 8.7）；验证集固定 20 批窗口，每 {EVAL_EVERY} 步测一次",
)
rec.save()
