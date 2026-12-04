"""18.2 不加均衡，路由会塌：balance="none" 与 "aux" 同初值、同批次训练对比。"""
from common.fmt import pct, table
from common.gpt import save
from common.paths import ckpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import device, seed_all, train_lm
from moe import build_pair, make_moe_cfg, route_metrics, uniform_entropy

STEPS = 700
EVAL_EVERY = 100
LOG_EVERY = 10
LR = 1e-3

v, dev = vocab(), device()
train_tok = lm_tokens("train")
val_tok = lm_tokens("val")

cfg_none = make_moe_cfg(len(v), balance="none")
cfg_aux = make_moe_cfg(len(v), balance="aux", aux_coef=0.01)
m_none, m_aux = build_pair(cfg_none, cfg_aux, seed=42, device=dev)

results = {}
for name, label, model in [("none", "无均衡（none）", m_none), ("aux", "辅助损失（aux）", m_aux)]:
    seed_all(0)
    xs, max_mean, max_worst, ents = [], [], [], []

    def on_step(step, mod, _loss):
        if step % LOG_EVERY == 0 or step == STEPS - 1:
            st = route_metrics(mod)
            xs.append(step + 1)
            max_mean.append(st["max_load_mean"])
            max_worst.append(st["max_load_worst"])
            ents.append(st["entropy"])

    hist = train_lm(model, train_tok, val_tok, steps=STEPS, lr=LR, warmup=100,
                    eval_every=EVAL_EVERY, seed=0, device=dev, on_step=on_step)
    final_st = route_metrics(model)
    results[name] = {
        "label": label, "hist": hist, "xs": xs,
        "max_mean": max_mean, "max_worst": max_worst, "ents": ents, "final": final_st,
    }

save(m_aux, ckpt("ch18/moe_aux.pt"), steps=STEPS, best_val=results["aux"]["hist"]["best"]["val"])
save(m_none, ckpt("ch18/moe_none.pt"), steps=STEPS, best_val=results["none"]["hist"]["best"]["val"])

u_ent = uniform_entropy(8)
# 选无均衡模型里最塌的那一层画 8 个专家的柱状图（避免跨层平均把不同层的塌陷抵消）
show_layer = max(range(len(results["none"]["final"]["per_layer_max"])),
                 key=lambda i: results["none"]["final"]["per_layer_max"][i])
rows = []
for name in ("none", "aux"):
    r = results[name]
    f = r["final"]
    rows.append([
        r["label"],
        round(r["hist"]["best"]["val"], 3),
        round(r["hist"]["val"][-1][1], 3),
        pct(f["max_load_mean"]),
        pct(f["max_load_worst"]),
        round(f["entropy"], 3),
    ])

header = ["均衡方式", "最好验证损失", "最终验证损失", "层均最大份额", "最塌层最大份额", "负载熵(nat)"]
print(f"8 专家 top-2，训练 {STEPS} 步，lr={LR}（均匀：单专家份额 12.5%、token 覆盖 25.0%、熵 {u_ent:.3f}）")
print(table(header, rows, align=["l", "r", "r", "r", "r", "r"]))

print("\n验证损失轨迹：")
val_steps = [s for s, _ in results["none"]["hist"]["val"]]
val_rows = [
    [results[n]["label"]] + [f"{l:.3f}" for _, l in results[n]["hist"]["val"]]
    for n in ("none", "aux")
]
print(table(["方式"] + [f"步{s}" for s in val_steps], val_rows, align=["l"] + ["r"] * len(val_steps)))

print(f"\n第 {show_layer + 1} 层各专家最终份额（8 个专家之和 = 100%，乘 2 为 token 覆盖率）：")
load_rows = [
    [results[n]["label"]] + [pct(x) for x in results[n]["final"]["per_layer_load"][show_layer]]
    for n in ("none", "aux")
]
print(table(["方式"] + [f"E{i}" for i in range(8)], load_rows, align=["l"] + ["r"] * 8))
print("\n各层最大份额（none）：" + " ".join(pct(x) for x in results["none"]["final"]["per_layer_max"]))
print("各层最大份额（aux ）：" + " ".join(pct(x) for x in results["aux"]["final"]["per_layer_max"]))

rec = Rec(__file__)
rec.curve(
    "max_load",
    "训练过程中最大专家的路由份额（6 层平均）",
    [
        {"name": results["none"]["label"], "x": results["none"]["xs"], "y": results["none"]["max_mean"]},
        {"name": results["aux"]["label"], "x": results["aux"]["xs"], "y": results["aux"]["max_mean"]},
    ],
    x={"label": "训练步数"},
    y={"label": "最大专家份额", "min": 0, "max": 0.55,
       "ref": [{"y": 0.125, "label": "均匀分配 12.5%"}, {"y": 0.5, "label": "top-2 单专家上限 50%"}]},
    note=f"8 专家 top-2，每 {LOG_EVERY} 步记录；份额按 2N 次路由归一化（乘 2 即 token 覆盖率）",
)
rec.bar(
    "final_load",
    f"第 {show_layer + 1} 层 8 个专家的最终路由份额",
    [f"专家 {i}" for i in range(8)],
    [
        {"name": results["none"]["label"], "values": results["none"]["final"]["per_layer_load"][show_layer]},
        {"name": results["aux"]["label"], "values": results["aux"]["final"]["per_layer_load"][show_layer]},
    ],
    y={"label": "路由份额", "unit": "%", "percent": True, "min": 0},
    note=f"训练 {STEPS} 步后的验证批次，均匀分布为每个专家 12.5%（乘 2 为 token 覆盖率）",
)
rec.table("summary", "无均衡与辅助损失对比", header, rows, align=["l", "r", "r", "r", "r", "r"],
          note=f"同初值、同批次训练 {STEPS} 步；均匀负载熵为 {u_ent:.3f} nat")
rec.save()
