# needs: ch24/24_4_poem_sft
# timeout: 600
"""用 SFT 诗 GPT 对每个题目采 4 首，按格律规则打分，取最高/最低分构造偏好对。"""
import statistics

import torch

from ch24.sft import sft_poems
from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import sample, tone_table, vocab
from common.rec import Rec
from common.train import Timer, device, seed_all
from pref import build_pairs, sample_poems, score_all

N_TRAIN, N_VAL = 1000, 200
K = 4
MAX_NEW = 40
TEMPERATURE = 0.9
TOP_K = 50
BATCH = 64

seed_all(0)
v, dev, tones = vocab(), device(), tone_table()
train_items = sft_poems("train")
test_items = sft_poems("test")
train_titles = [p["title"] for p in sample(train_items, N_TRAIN, seed=0)]
val_titles = [p["title"] for p in sample(test_items, N_VAL, seed=1)]
real_texts = [p["text"] for p in test_items]

model, _ = load(ckpt("poem_gpt/sft.pt"), device=dev)
with Timer() as t:
    train_samples = sample_poems(model, v, train_titles, k=K, max_new=MAX_NEW,
                                 temperature=TEMPERATURE, top_k=TOP_K, seed=0, batch=BATCH)
    val_samples = sample_poems(model, v, val_titles, k=K, max_new=MAX_NEW,
                               temperature=TEMPERATURE, top_k=TOP_K, seed=1, batch=BATCH)
train_pairs = build_pairs(train_titles, train_samples, tones)
val_pairs = build_pairs(val_titles, val_samples, tones)
n_chars = sum(len(t) for texts in train_samples + val_samples for t in texts)

model_sc = [s for texts in train_samples + val_samples for s in score_all(texts, tones)]
real_sc = score_all(real_texts, tones)
model_mean = statistics.mean(s["score"] for s in model_sc)
real_mean = statistics.mean(s["score"] for s in real_sc)
# 真实诗的分数在模型采样分布里的分位：中位秩（严格低于记 1，同分记 0.5）
ranks = [(sum(1 for s in model_sc if s["score"] < r["score"])
          + 0.5 * sum(1 for s in model_sc if s["score"] == r["score"])) / len(model_sc)
         for r in real_sc]
gaps = [p["gap"] for p in train_pairs]
gap_sorted = sorted(gaps)

print(f"偏好数据：SFT 在 {N_TRAIN + N_VAL} 个题目上各采 {K} 首，共 {len(model_sc)} 首、{n_chars} 字，"
      f"{t.seconds:.1f} 秒（{n_chars / t.seconds:.0f} 字/秒；温度 {TEMPERATURE}，top-{TOP_K}）")
print(f"词表 {len(v)} 字；平仄表 {len(tones)} 字")
print(f"规则分 = (0.5×格式 + 0.5×平仄) × (1 − 重复率)；重复率 = 1 − 不同汉字数/总字数")
print(f"模型采样：均分 {model_mean:.3f}，中位 {statistics.median(s['score'] for s in model_sc):.3f}，"
      f"格式合规 {pct(statistics.mean(s['fmt'] for s in model_sc))}，"
      f"平仄对位均值 {statistics.mean(s['tone'] for s in model_sc):.3f}，"
      f"重复率 {pct(statistics.mean(s['rep'] for s in model_sc))}")
print(f"真实诗（{len(real_texts)} 首留出五绝/七绝）：均分 {real_mean:.3f}，"
      f"平仄对位均值 {statistics.mean(s['tone'] for s in real_sc):.3f}，"
      f"重复率 {pct(statistics.mean(s['rep'] for s in real_sc))}")
print(f"真实诗均分在模型采样里的平均分位 {pct(statistics.mean(ranks))}；"
      f"真实诗升到模型采样前 25% 的占 {pct(statistics.mean(1.0 if r >= 0.75 else 0.0 for r in ranks))}")
print(f"偏好对：训练 {len(train_pairs)}，留出 {len(val_pairs)}；分数差中位 {statistics.median(gaps):.3f}，"
      f"均值 {statistics.mean(gaps):.3f}，差为 0 的 {sum(1 for g in gaps if g == 0)} 对，"
      f"差 ≥0.2 的 {sum(1 for g in gaps if g >= 0.2)} 对")

torch.save({"train": train_pairs, "val": val_pairs,
            "model_scores": [s["score"] for s in model_sc],
            "real_scores": [s["score"] for s in real_sc],
            "meta": {"k": K, "temperature": TEMPERATURE, "top_k": TOP_K,
                     "seconds": t.seconds, "n_train": N_TRAIN, "n_val": N_VAL}},
           ckpt("ch26/preferences.pt"))

rows = []
for p in [train_pairs[i] for i in (0, 4, 5, 1)]:
    rows.append([p["title"], f"{p['s_chosen']:.3f} → {p['s_rejected']:.3f}（{p['gap']:.3f}）",
                 p["chosen"], p["rejected"]])
print()
print(table(["题目", "分数（选中 → 弃用）", "选中的诗", "弃用的诗"], rows,
            align=["l", "r", "l", "l"]))

rec = Rec(__file__)
edges = [i / 20 for i in range(21)]
cnt_m = [0] * 20
cnt_r = [0] * 20
for s in model_sc:
    cnt_m[min(19, int(s["score"] * 20))] += 1
for s in real_sc:
    cnt_r[min(19, int(s["score"] * 20))] += 1
rec.hist("scores", "规则分分布：模型采样与真实诗",
         edges,
         [{"name": f"SFT 采样（{len(model_sc)} 首）", "counts": [c / len(model_sc) for c in cnt_m]},
          {"name": f"真实诗（{len(real_sc)} 首）", "counts": [c / len(real_sc) for c in cnt_r]}],
         x={"label": "规则分"}, y={"label": "样本占比"},
         note="规则分 =(0.5×格式+0.5×平仄)×(1−重复率)；重复率 = 1 − 不同汉字数/总字数")
rec.table("pairs", "构造出的偏好对（4 对样例）",
          ["题目", "分数（选中 → 弃用）", "选中的诗", "弃用的诗"], rows,
          align=["l", "r", "l", "l"],
          note=f"{len(train_pairs)} 对训练、{len(val_pairs)} 对留出；每对是同一题目 4 首里的最高分与最低分")
rec.save()
