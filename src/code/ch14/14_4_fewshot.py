"""上下文学习：Qwen3-0.6B-Base 做唐诗 4 选 1 对句题，测试 0/1/2/4/8 个示例的准确率。"""
import math
import random

import torch

from common.fmt import pct, table
from common.hf import load
from common.poems import couplets, sample
from common.rec import Rec
from common.train import device

MODEL_NAME = "Qwen3-0.6B-Base"
SHOTS = (0, 1, 2, 4, 8)
N_TEST = 200         # 200 道测试题（五言 100 + 七言 100）
LETTERS = ("A", "B", "C", "D")


def make_question(item, pool, rng, ans_idx=None):
    """构造一道 4 选 1 对句题：1 个原诗下句 + 3 个同字数别诗下句。"""
    distractors = []
    while len(distractors) < 3:
        cand = rng.choice(pool)
        if cand["tgt"] != item["tgt"] and cand["src"] != item["src"] and cand["tgt"] not in distractors:
            distractors.append(cand["tgt"])
    idx = rng.randrange(4) if ans_idx is None else ans_idx
    opts = distractors[:]
    opts.insert(idx, item["tgt"])
    return {"src": item["src"], "tgt": item["tgt"], "opts": opts,
            "ans": LETTERS[idx], "len": len(item["src"])}


def fmt_item(q, with_answer=False):
    lines = [f"上句：{q['src']}"]
    lines += [f"{L}. {opt}" for L, opt in zip(LETTERS, q["opts"])]
    lines.append(f"答案：{q['ans']}" if with_answer else "答案：")
    return "\n".join(lines)


def build_prompt(demos, q):
    head = "以下每题给出一句唐诗上句和四个选项，选出原诗的下句。"
    blocks = [head] + [fmt_item(d, with_answer=True) for d in demos] + [fmt_item(q, with_answer=False)]
    return "\n\n".join(blocks)


# ANCHOR: score_choices
@torch.no_grad()
def score_letters(model, tok, prompt, letter_ids):
    """一次前向，取 prompt 末尾位置上 A/B/C/D 四个字母的 logprob。"""
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)  # [1, T]
    logp = model(ids).logits[0, -1].float().log_softmax(-1)  # [V]
    return [float(logp[i]) for i in letter_ids]
# ANCHOR_END: score_choices


rng = random.Random(42)
val_pairs = couplets("val")
test_pairs = couplets("test")
val5 = [p for p in val_pairs if len(p["src"]) == 5]
val7 = [p for p in val_pairs if len(p["src"]) == 7]
test5 = [p for p in test_pairs if len(p["src"]) == 5]
test7 = [p for p in test_pairs if len(p["src"]) == 7]

# 8 个示例：五言和七言交替，正确答案均匀分布在 A/B/C/D
demo5 = sample(val5, 4, seed=10)
demo7 = sample(val7, 4, seed=11)
demos = []
for i in range(4):
    demos.append(make_question(demo5[i], val5, rng, ans_idx=(2 * i) % 4))
    demos.append(make_question(demo7[i], val7, rng, ans_idx=(2 * i + 1) % 4))

half = N_TEST // 2
pick5 = sample(test5, half, seed=20)
pick7 = sample(test7, N_TEST - half, seed=21)
questions = [make_question(p, test5, rng) for p in pick5] + [make_question(p, test7, rng) for p in pick7]

tok, model = load(MODEL_NAME, device=device())
letter_ids = [tok(L, add_special_tokens=False)["input_ids"][0] for L in LETTERS]
print(f"模型：{MODEL_NAME}；测试题 {len(questions)} 道（五言 {half}，七言 {N_TEST - half}），随机基线 25.0%")

acc_all, acc_5, acc_7 = [], [], []
sample_scores, pred_counts = {}, {}
for k in SHOTS:
    ok_all = ok_5 = ok_7 = 0
    counts = {L: 0 for L in LETTERS}
    for idx, q in enumerate(questions):
        prompt = build_prompt(demos[:k], q)
        lps = score_letters(model, tok, prompt, letter_ids)
        pred = LETTERS[max(range(4), key=lambda j: lps[j])]
        counts[pred] += 1
        hit = int(pred == q["ans"])
        ok_all += hit
        if q["len"] == 5:
            ok_5 += hit
        else:
            ok_7 += hit
        if k in (0, 8) and idx in (0, 1, 2, half, half + 1, half + 2):
            m = max(lps)
            probs = [math.exp(x - m) for x in lps]
            z = sum(probs)
            probs = [p / z for p in probs]
            sample_scores[(idx, k)] = (pred, lps, probs)
    pred_counts[k] = counts
    acc_all.append(ok_all / len(questions))
    acc_5.append(ok_5 / half)
    acc_7.append(ok_7 / (N_TEST - half))

acc_rows = [[k, pct(a), pct(a5), pct(a7)] for k, a, a5, a7 in zip(SHOTS, acc_all, acc_5, acc_7)]
print("\n准确率随示例数的变化：")
print(table(["示例数", "总准确率", "五言", "七言"], acc_rows, align=["r", "r", "r", "r"]))

ans_cnt = {L: sum(1 for q in questions if q["ans"] == L) for L in LETTERS}
dist_rows = [["真实答案"] + [ans_cnt[L] for L in LETTERS]]
for k in (0, 1, 8):
    dist_rows.append([f"{k}-shot"] + [pred_counts[k][L] for L in LETTERS])
print("\n200 道测试题的选项字母分布：")
print(table(["设置", "A", "B", "C", "D"], dist_rows, align=["l", "r", "r", "r", "r"]))

print("\n部分测试题在 0-shot 与 8-shot 下的候选分数（归一化概率）：")
samp_indices = [0, 1, 2, half, half + 1, half + 2]
samp_rows = []
for idx in samp_indices:
    q = questions[idx]
    ans_i = LETTERS.index(q["ans"])
    p0, _, pr0 = sample_scores[(idx, 0)]
    p8, _, pr8 = sample_scores[(idx, 8)]
    samp_rows.append([
        q["src"], f"{q['ans']}.{q['tgt']}",
        f"{p0} ({pct(pr0[ans_i])})",
        f"{p8} ({pct(pr8[ans_i])})",
    ])
samp_cols = ["上句", "原诗下句", "0-shot 选(正项概率)", "8-shot 选(正项概率)"]
print(table(samp_cols, samp_rows, align=["l", "l", "r", "r"]))

rec = Rec(__file__)
rec.curve("acc", "对句 4 选 1 准确率随示例数变化",
          [{"name": "总准确率", "x": list(SHOTS), "y": [a * 100 for a in acc_all]},
           {"name": "五言", "x": list(SHOTS), "y": [a * 100 for a in acc_5]},
           {"name": "七言", "x": list(SHOTS), "y": [a * 100 for a in acc_7]}],
          x={"label": "示例数（shot）"},
          y={"label": "准确率（%）", "min": 20, "max": 55, "ref": [{"y": 25, "label": "随机猜（25%）"}]},
          note=f"{MODEL_NAME}，{len(questions)} 道测试题（五言、七言各半），仅对字母取 logprob")
rec.table("table", "部分测试题在 0-shot 与 8-shot 下的表现", samp_cols, samp_rows,
          align=["l", "l", "r", "r"],
          note="括号内为四个选项字母经 softmax 归一化后落在正确答案上的概率")
rec.save()
