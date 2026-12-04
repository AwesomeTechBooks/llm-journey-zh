# needs: ch26/26_1_preferences
# timeout: 600
"""Bradley–Terry 奖励模型：SFT 诗 GPT 换成标量头，在 1000 对偏好上训练，测成对准确率。"""
import statistics

import torch

from ch24.sft import pad_xy
from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import Timer, device, lr_at, seed_all
from pref import bt_loss, encode_pair, make_reward_model, reward_scores

STEPS, BATCH, LR, WARMUP, EVAL_EVERY = 600, 16, 5e-5, 50, 50

seed_all(0)
v, dev = vocab(), device()
data = torch.load(ckpt("ch26/preferences.pt"), map_location="cpu", weights_only=False)
train, val = data["train"], data["val"]
enc = {id(p): (encode_pair(v, p["title"], p["chosen"]), encode_pair(v, p["title"], p["rejected"]))
       for p in train + val}
print(f"偏好对：{len(train)} 对训练，{len(val)} 对留出；负样本即分数更低的同一题目的诗")

model, _ = load(ckpt("poem_gpt/sft.pt"), device=dev)
model = make_reward_model(model)
opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0,
                        fused=dev == "cuda")
gen = torch.Generator().manual_seed(0)


@torch.no_grad()
def evaluate(pairs, n=16):
    model.eval()
    losses, diffs, wins = [], [], 0
    for s in range(0, len(pairs), n):
        ps = pairs[s:s + n]
        cw = [enc[id(p)][0] for p in ps]
        cl = [enc[id(p)][1] for p in ps]
        xw, yw = pad_xy(cw, v.pad, dev)
        xl, yl = pad_xy(cl, v.pad, dev)
        lw = torch.tensor([len(x) for x, _ in cw], device=dev)
        ll = torch.tensor([len(x) for x, _ in cl], device=dev)
        loss, rw, rl = bt_loss(model, xw, yw, lw, xl, yl, ll)
        losses.append(float(loss))
        diffs += (rw - rl).tolist()
        wins += int(((rw - rl) > 0).sum())
    model.train()
    return statistics.mean(losses), diffs, wins / len(pairs)


hist = {"train": [], "val": []}
run, run_n = 0.0, 0
model.train()
with Timer() as t:
    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0 or step == STEPS:
            vl, vd, vacc = evaluate(val)
            hist["val"].append((step, vl, vacc))
            if run_n:
                hist["train"].append((step, run / run_n))
                run, run_n = 0.0, 0
        if step == STEPS:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, STEPS, LR, warmup=WARMUP, schedule="cosine", min_ratio=0.1)
        idx = torch.randint(0, len(train), (BATCH,), generator=gen).tolist()
        ps = [train[i] for i in idx]
        cw = [enc[id(p)][0] for p in ps]
        cl = [enc[id(p)][1] for p in ps]
        xw, yw = pad_xy(cw, v.pad, dev)
        xl, yl = pad_xy(cl, v.pad, dev)
        lw = torch.tensor([len(x) for x, _ in cw], device=dev)
        ll = torch.tensor([len(x) for x, _ in cl], device=dev)
        loss, _, _ = bt_loss(model, xw, yw, lw, xl, yl, ll)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run += float(loss)
        run_n += 1

train_loss, _, train_acc = evaluate(train)
val_loss, val_diff, val_acc = evaluate(val)
print(f"训练 {STEPS} 步、{t.seconds:.1f} 秒：训练 BT 损失 {train_loss:.3f}（成对准确率 {pct(train_acc)}），"
      f"留出 BT 损失 {val_loss:.3f}（成对准确率 {pct(val_acc)}）")

# 按分数差分桶：差距大的对应当更容易分
edges = [(0.0, 0.001), (0.001, 0.1), (0.1, 0.25), (0.25, 1.01)]
names = ["差 = 0", "0 < 差 < 0.1", "0.1 ≤ 差 < 0.25", "差 ≥ 0.25"]
rows, cats, accs = [], [], []
for (a, b), name in zip(edges, names):
    sel = [i for i, p in enumerate(val) if a <= p["gap"] < b]
    if not sel:
        continue
    acc = sum(1 for i in sel if val_diff[i] > 0) / len(sel)
    rows.append([name, len(sel), f"{statistics.mean(val[i]['gap'] for i in sel):.3f}",
                 f"{statistics.mean(val_diff[i] for i in sel):.3f}", pct(acc)])
    cats.append(name)
    accs.append(acc)
rows.append(["全部", len(val), f"{statistics.mean(p['gap'] for p in val):.3f}",
             f"{statistics.mean(val_diff):.3f}", pct(val_acc)])
print()
print(table(["分数差分桶", "对数", "平均规则分差", "平均奖励分差", "成对准确率"], rows,
            align=["l", "r", "r", "r", "r"]))
print(f"奖励分差 >0 的对占 {pct(val_acc)}；分差绝对值中位 {statistics.median(abs(x) for x in val_diff):.3f}")

rec = Rec(__file__)
rec.curve("rm_curve", "奖励模型的 Bradley–Terry 损失",
          [{"name": "训练", "x": [s for s, _ in hist["train"]],
            "y": [l for _, l in hist["train"]]},
           {"name": "留出", "dash": True, "x": [s for s, _, _ in hist["val"]],
            "y": [l for _, l, _ in hist["val"]]}],
          x={"label": "训练步数"}, y={"label": "−log σ(r_chosen − r_rejected)"},
          marks=[{"x": 150, "label": "留出损失最低"}],
          note="1000 对训练、200 对留出；奖励模型从第 24 章 SFT 权重出发，词表头换成标量头")
rec.bar("rm_acc", "留出偏好对上按规则分差分桶的成对准确率",
        cats, [{"name": "成对准确率", "values": accs}],
        y={"label": "准确率", "percent": True, "min": 0, "max": 1},
        note="200 对留出偏好对；桶按规则分差划分，本章留出集里没有差为 0 的对")
rec.save()
