# needs: ch26/26_1_preferences
# needs: ch24/24_4_poem_sft
# timeout: 900
"""β 消融：β=0.02/0.1/0.5 各训 300 步，测平仄对位率、重复率、隐式奖励差和 KL。"""
import torch

from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import tone_table, vocab
from common.rec import Rec
from common.train import device, seed_all
from pref import pair_metrics, rule_metrics, train_dpo

BETAS = [0.02, 0.1, 0.5]
STEPS, EVAL_EVERY = 300, 50
BATCH, LR, WARMUP = 8, 1e-5, 20

seed_all(0)
v, dev, tones = vocab(), device(), tone_table()
data = torch.load(ckpt("ch26/preferences.pt"), map_location="cpu", weights_only=False)
train_pairs, val_pairs = data["train"], data["val"]
val_titles = [p["title"] for p in val_pairs]
ref_sft, _ = load(ckpt("poem_gpt/sft.pt"), device=dev)
ref_sft.eval()
print(f"{len(train_pairs)} 对训练偏好对，{len(val_pairs)} 对留出；每组都从同一个 SFT 权重、"
      f"同一批数据顺序出发，只改 β")

results, curves = [], {}
for beta in BETAS:
    seed_all(0)
    policy, _ = load(ckpt("poem_gpt/sft.pt"), device=dev)
    ref, _ = load(ckpt("poem_gpt/sft.pt"), device=dev)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    def evaluate(step, model):
        m, _ = rule_metrics(model, v, val_titles, tones, greedy=True)
        return {"step": step, "rule": m}

    hist = train_dpo(policy, ref, train_pairs, v, beta, STEPS, batch_size=BATCH, lr=LR,
                     warmup=WARMUP, seed=7, eval_every=EVAL_EVERY, eval_fn=evaluate,
                     with_ref=True, device=dev)
    ev = hist["evals"]
    pm = pair_metrics(policy, ref_sft, val_pairs, v, beta, dev)
    results.append({"beta": beta, "tone": ev[-1]["rule"]["tone"], "rep": ev[-1]["rule"]["rep"],
                    "fmt": ev[-1]["rule"]["fmt"], "score": ev[-1]["rule"]["score"],
                    "reward": pm["reward_gap"], "kl": pm["kl"]})
    curves[beta] = ([e["step"] for e in ev], [e["rule"]["tone"] for e in ev])

print()
print(table(["β", "平仄对位率", "重复率", "格式合规率", "规则分", "隐式奖励差", "KL"],
            [[f"{r['beta']:g}", pct(r["tone"]), pct(r["rep"]), pct(r["fmt"]),
              f"{r['score']:.3f}", f"{r['reward']:.4f}", f"{r['kl']:.4f}"] for r in results],
            align=["l", "r", "r", "r", "r", "r", "r"]))
print(f"β 从 {BETAS[0]:g} 到 {BETAS[-1]:g}（25 倍）：KL {results[0]['kl']:.4f} → {results[-1]['kl']:.4f}，"
      f"平仄对位率 {pct(results[0]['tone'])} → {pct(results[-1]['tone'])}；"
      f"SFT 起点平仄对位率 {pct(curves[BETAS[0]][1][0])}")

rec = Rec(__file__)
rec.curve("beta", "三个 β 下留出题目的平仄对位率",
          [{"name": f"β={b:g}", "x": curves[b][0], "y": curves[b][1]} for b in BETAS],
          x={"label": "训练步数"}, y={"label": "平仄对位率", "min": 0.9, "max": 1},
          note="200 个留出题目上贪心生成各 1 首；每组从同一个 SFT 权重出发，300 步；纵轴从 0.9 起")
rec.bar("kl", "三个 β 训练结束时的 KL", [f"β={r['beta']:g}" for r in results],
        [{"name": "KL(π‖π_ref)", "values": [r["kl"] for r in results]}],
        y={"label": "KL（nat/首）", "min": 0},
        note="200 对留出偏好对，每条回答所有答案 token 的 KL 之和；同一初值、同一数据顺序")
rec.save()
