"""18.4 容量：CF=2.0 与 CF=0.5 同初值、同批次训练对比，记录丢 token 率与验证损失。"""
import math

from common.fmt import pct, table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import device, lm_eval, seed_all, train_lm
from moe import build_pair, make_moe_cfg, route_metrics

STEPS = 700
EVAL_EVERY = 100
LOG_EVERY = 10
BATCH = 64
CTX = 128

v, dev = vocab(), device()
train_tok = lm_tokens("train")
val_tok = lm_tokens("val")

cfg_hi = make_moe_cfg(len(v), balance="aux", aux_coef=0.01, capacity=2.0)
cfg_lo = make_moe_cfg(len(v), balance="aux", aux_coef=0.01, capacity=0.5)
m_hi, m_lo = build_pair(cfg_hi, cfg_lo, seed=42, device=dev)

results = {}
for key, cf, label, model in [("hi", 2.0, "CF = 2.0", m_hi), ("lo", 0.5, "CF = 0.5", m_lo)]:
    seed_all(0)
    xs, drops = [], []

    def on_step(step, mod, _loss):
        if step % LOG_EVERY == 0 or step == STEPS - 1:
            st = route_metrics(mod)
            xs.append(step + 1)
            drops.append(st["dropped"])

    hist = train_lm(model, train_tok, val_tok, steps=STEPS, batch_size=BATCH, lr=1e-3, warmup=100,
                    eval_every=EVAL_EVERY, seed=0, device=dev, on_step=on_step)
    # 另测一次推理时去掉容量限制的验证损失
    for b in model.blocks:
        b.ff.m.capacity = 0.0
    val_nocap = lm_eval(model, val_tok, CTX, batch_size=BATCH, device=dev)
    for b in model.blocks:
        b.ff.m.capacity = cf

    cap_slots = math.ceil(BATCH * CTX * 2 / 8 * cf)
    results[key] = {
        "cf": cf, "label": label, "cap": cap_slots,
        "hist": hist, "xs": xs, "drops": drops,
        "mean_drop": sum(drops) / len(drops),
        "late_drop": sum(drops[-20:]) / len(drops[-20:]),
        "val_nocap": val_nocap,
    }

rows = []
for key in ("hi", "lo"):
    r = results[key]
    rows.append([
        r["label"],
        r["cap"],
        pct(r["mean_drop"]),
        pct(r["late_drop"]),
        round(r["hist"]["best"]["val"], 3),
        round(r["hist"]["val"][-1][1], 3),
        round(r["val_nocap"], 3),
    ])

header = ["容量因子", "每专家容量(槽)", "全程丢弃率", "后200步丢弃率", "最好验证损失", "最终验证损失", "验证不限容"]
print(f"批 {BATCH}×{CTX} = {BATCH * CTX} token，8 专家 top-2（均匀负载 2048 槽/专家），训练 {STEPS} 步")
print(table(header, rows, align=["l", "r", "r", "r", "r", "r", "r"]))

print("\n验证损失轨迹：")
val_steps = [s for s, _ in results["hi"]["hist"]["val"]]
val_rows = [
    [results[k]["label"]] + [f"{l:.3f}" for _, l in results[k]["hist"]["val"]]
    for k in ("hi", "lo")
]
print(table(["设置"] + [f"步{s}" for s in val_steps], val_rows, align=["l"] + ["r"] * len(val_steps)))

rec = Rec(__file__)
rec.curve(
    "drop_rate",
    "训练过程中被丢弃的路由槽位比例（6 层平均）",
    [
        {"name": results["hi"]["label"], "x": results["hi"]["xs"], "y": results["hi"]["drops"]},
        {"name": results["lo"]["label"], "x": results["lo"]["xs"], "y": results["lo"]["drops"]},
    ],
    x={"label": "训练步数"},
    y={"label": "丢弃比例", "min": 0, "max": 0.65, "ref": [{"y": 0.5, "label": "CF=0.5 的理论下限 50%"}]},
    note=f"8 专家 top-2 + 辅助损失，每 {LOG_EVERY} 步记录；超出容量的 token 跳过该专家直接走残差",
)
rec.table("capacity", "不同容量因子下的丢弃率与验证损失", header, rows, align=["l", "r", "r", "r", "r", "r", "r"],
          note=f"同初值、同批次训练 {STEPS} 步；批大小 {BATCH}×{CTX}")
rec.save()
