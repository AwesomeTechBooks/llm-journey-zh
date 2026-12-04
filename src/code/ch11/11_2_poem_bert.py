"""诗 BERT：在唐诗上训练字符级 MLM，对比双向 15%、双向 50% 和因果 15%。"""
import random

import torch

from common.fmt import pct, table
from common.gpt import GPT, GPTConfig
from common.poems import lm_tokens, load_poems, sample, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all
from mlm import train_mlm

STEPS = 1200
EVAL_EVERY = 200
CTX = 128
PUNCTS = set("，。！？；、：")

seed_all(0)
dev = device()
v = vocab()
MASK_ID = len(v)
VOCAB_SIZE = len(v) + 1

train_tokens = lm_tokens("train")
val_tokens = lm_tokens("val")
test_poems = sample(load_poems("test"), 500, seed=0)


def make_test_masks(poems, prob, seed):
    """在 500 首留出诗的汉字位置上按 prob 固定挖空（每首至少挖 1 个汉字）。"""
    rng = random.Random(seed)
    items = []
    for p in poems:
        text = p["text"][:CTX]
        ids = v.encode(text)
        cand = [i for i, ch in enumerate(text) if ch not in PUNCTS and ids[i] >= 4]
        if not cand:
            continue
        pos = [i for i in cand if rng.random() < prob]
        if not pos:
            pos = [rng.choice(cand)]
        items.append((text, ids, pos))
    return items


@torch.no_grad()
def eval_fill(model, items, batch_size=64):
    """把挖空位置全部替换成 <mask>，按诗长分组推理（不补 <pad>），统计 top-1、top-5 及句首/句尾准确率。"""
    model.eval()
    top1 = top5 = total = 0
    head_hit = head_n = tail_hit = tail_n = 0
    by_len = {}
    for item in items:
        by_len.setdefault(len(item[1]), []).append(item)
    for length in sorted(by_len):
        group = by_len[length]
        for i in range(0, len(group), batch_size):
            chunk = group[i:i + batch_size]
            x = torch.tensor([ids for _, ids, _ in chunk], dtype=torch.long, device=dev)
            for b, (_, _, pos) in enumerate(chunk):
                for j in pos:
                    x[b, j] = MASK_ID
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits, _, _ = model(x)
            logits = logits.float()
            logits[:, :, MASK_ID] = float("-inf")             # 推理时不让模型猜回 <mask>
            logits[:, :, :4] = float("-inf")                  # 跳过特殊符号
            for b, (text, ids, pos) in enumerate(chunk):
                for j in pos:
                    gold = ids[j]
                    top = logits[b, j].topk(5).indices.tolist()
                    hit1 = int(top[0] == gold)
                    top1 += hit1
                    top5 += int(gold in top)
                    total += 1
                    is_head = (j == 0) or (text[j - 1] in PUNCTS)
                    is_tail = (j + 1 < len(text)) and (text[j + 1] in PUNCTS)
                    if is_head:
                        head_hit += hit1
                        head_n += 1
                    elif is_tail:
                        tail_hit += hit1
                        tail_n += 1
    return {
        "top1": top1 / total,
        "top5": top5 / total,
        "total": total,
        "head_top1": head_hit / max(1, head_n),
        "head_n": head_n,
        "tail_top1": tail_hit / max(1, tail_n),
        "tail_n": tail_n,
    }


@torch.no_grad()
def predict_one(model, text, pos, k=3):
    """预测单个空的前 k 个候选字及概率。"""
    model.eval()
    ids = v.encode(text[:CTX])
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    x[0, pos] = MASK_ID
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        lg = model(x)[0][0, pos].float()
    lg[MASK_ID] = float("-inf")
    lg[:4] = float("-inf")
    top = lg.softmax(-1).topk(k)
    return [(v.itos[int(i)], float(p)) for i, p in zip(top.indices, top.values)]


test_15 = make_test_masks(test_poems, prob=0.15, seed=10)
test_50 = make_test_masks(test_poems, prob=0.50, seed=11)

configs = [
    ("双向 15%", False, 0.15, test_15),
    ("双向 50%", False, 0.50, test_50),
    ("因果 15%", True, 0.15, test_15),
]

models, curves, stats = {}, {}, {}
rows = []
for name, causal, prob, eval_set in configs:
    seed_all(0)
    cfg = GPTConfig(vocab=VOCAB_SIZE, ctx=CTX, n_layer=6, n_head=6, d=384, causal=causal)
    model = GPT(cfg).to(dev)
    hist = train_mlm(
        model, train_tokens, val_tokens, MASK_ID, prob=prob,
        steps=STEPS, batch_size=64, lr=1e-3, warmup=min(60, STEPS // 5),
        eval_every=EVAL_EVERY, eval_prob=0.15, seed=0, device=dev,
    )
    res = eval_fill(model, eval_set)
    models[name] = model
    curves[name] = hist["val"]
    stats[name] = res
    rows.append([
        name, fmt_count(count_params(model)), round(hist["masked_per_step"]),
        round(hist["val"][-1][1], 3),
        pct(res["top1"]), pct(res["top5"]),
        pct(res["head_top1"]), pct(res["tail_top1"]), round(hist["seconds"], 1),
    ])

# 额外对照：把双向 50% 放到 15% 测试空上，看测试掩码率变化的影响
res_50_on_15 = eval_fill(models["双向 50%"], test_15)

print(f"词表 {VOCAB_SIZE}（含 1 个 <mask>），每模型训练 {STEPS} 步，统一按 15% 验证掩码评损失，留出测试集 500 首诗：")
print(table(
    ["模型", "参数", "每步监督数", "验证损失", "top-1", "top-5", "句首 top-1", "句尾 top-1", "耗时(s)"],
    rows,
))
print(f"对照：双向 50% 在 15% 测试空上 top-1={pct(res_50_on_15['top1'])}，top-5={pct(res_50_on_15['top5'])}")
print(f"15% 测试空总数={stats['双向 15%']['total']}（句首 {stats['双向 15%']['head_n']}、句尾 {stats['双向 15%']['tail_n']}）；"
      f"50% 测试空总数={stats['双向 50%']['total']}")

# 挑 5 个留出句做填空对照（覆盖句首、句中、句尾位置，固定抽样）
picks = [p for p in test_poems if p["form"] in ("五律", "五绝", "七绝", "七律") and len(p["lines"]) >= 2][:5]
pos_plan = [0, 1, 2, 0, 4]                                # 覆盖句首、句中、句尾
fill_rows = []
for p, pos in zip(picks, pos_plan):
    sent = p["lines"][0] + "，" + p["lines"][1] + "。"
    gold = sent[pos]
    masked_sent = sent[:pos] + "_" + sent[pos + 1:]
    bi_top = predict_one(models["双向 15%"], sent, pos, k=3)
    ca_top = predict_one(models["因果 15%"], sent, pos, k=3)
    top3_str = "  ".join(f"{c}({p_:.2f})" for c, p_ in bi_top)
    fill_rows.append([masked_sent, gold, bi_top[0][0], ca_top[0][0], top3_str])

print("\n5 个留出诗句的填空对照（_ 表示 <mask>）：")
print(table(["诗句", "原字", "双向 top-1", "因果 top-1", "双向 top-3"], fill_rows, align=["l", "l", "l", "l", "l"]))

# 顺便看双向 15% 诗 BERT 填三联经典诗句（留给 11.3 与 bert-base-chinese 对照）
classic = [
    ("床前明月光，疑是地上霜。", 9),
    ("白日依山尽，黄河入海流。", 4),
    ("举头望明月，低头思故乡。", 4),
]
cls_rows = []
for sent, pos in classic:
    bi_top = predict_one(models["双向 15%"], sent, pos, k=3)
    cls_rows.append([sent[:pos] + "_" + sent[pos + 1:], sent[pos],
                     "  ".join(f"{c}({p_:.2f})" for c, p_ in bi_top)])
print("\n双向 15% 诗 BERT 填三联名句（供 11.3 对照）：")
print(table(["诗句", "原字", "双向 15% 前 3 候选"], cls_rows, align=["l", "l", "l"]))

rec = Rec(__file__)
rec.curve(
    "loss",
    "三种诗 BERT 的验证集 MLM 损失",
    [{"name": n, "x": [s for s, _ in c], "y": [l for _, l in c]} for n, c in curves.items()],
    x={"label": "训练步数"},
    y={"label": "交叉熵（nat）"},
    note=f"6 层 d=384（约 13M），统一用同一份 15% 验证掩码评估（含标点与 80/10/10 规则），训练 {STEPS} 步",
)
rec.bar(
    "acc",
    "500 首留出诗上的填字准确率",
    categories=[n for n, _, _, _ in configs],
    series=[
        {"name": "top-1", "values": [stats[n]["top1"] for n, _, _, _ in configs]},
        {"name": "top-5", "values": [stats[n]["top5"] for n, _, _, _ in configs]},
    ],
    y={"label": "准确率", "unit": "%", "percent": True, "min": 0},
    note="按各自训练掩码率（15% 或 50%）只在汉字位置挖空，评测时全部换为 <mask>",
)
rec.table(
    "fill",
    "留出诗句的填空对照（双向 15% vs 因果 15%）",
    columns=["诗句（_ 为空）", "原字", "双向 top-1", "因果 top-1", "双向 top-3"],
    rows=fill_rows,
    align=["l", "l", "l", "l", "l"],
    note="从 500 首留出诗取前 5 首律绝，分别在句首、句中、句尾挖空",
)
rec.save()
