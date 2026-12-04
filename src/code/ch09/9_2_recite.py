# timeout: 600
"""9.3：原版编码器-解码器 Transformer 做倒背（4-40 字），与第 6 章 GRU 对比。"""
import json

import torch

from common.fmt import pct, table
from common.paths import CODE
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import Timer, count_params, device, fmt_count, seed_all
from transformer import Seq2SeqTransformer, evaluate, recite_pairs, train_seq2seq

STEPS = 2000
BATCH_SIZE = 256
LR = 1e-3
WARMUP = 200
LOG_EVERY = 200
LENGTHS = list(range(4, 41))
TEST_LENGTHS = [5, 10, 15, 20, 25, 30, 35, 40]


def read_ch06_recite():
    data = json.loads((CODE / "ch06/6_2_recite_attention.rec.json").read_text(encoding="utf-8"))
    series = data["views"]["acc_by_len"]["series"]
    return {s["name"]: dict(zip(s["x"], s["y"])) for s in series}


v, dev = vocab(), device()
train_data = recite_pairs("train", LENGTHS, 6000, seed=1)
val_data = recite_pairs("val", LENGTHS, 40, seed=2)
test_data = recite_pairs("test", TEST_LENGTHS, 200, seed=3)
print(f"训练 {len(train_data)} 段，测试 {len(test_data)} 段（每个长度 200 段）")

seed_all(0)
model = Seq2SeqTransformer(len(v), d=256, n_head=4, n_layer=4, d_ff=1024, dropout=0.0).to(dev)
with Timer() as t:
    hist = train_seq2seq(model, train_data, val_data, steps=STEPS, dev=dev, bos=v.bos,
                         batch_size=BATCH_SIZE, lr=LR, warmup=WARMUP, schedule="cosine",
                         log_every=LOG_EVERY, seed=0)

test_loss, test_acc, pos_acc = evaluate(model, test_data, dev, v.bos)
by_len = {L: sum(a for (n, _), a in pos_acc.items() if n == L) / L for L in TEST_LENGTHS}
print(f"Transformer：参数 {fmt_count(count_params(model))}，训练 {STEPS} 步用 {t.seconds:.1f} 秒，"
      f"测试损失 {test_loss:.4f}，总体准确率 {pct(test_acc)}")

ch06 = read_ch06_recite()
rows = [[L, pct(ch06["没有注意力"][L]), pct(ch06["加性注意力"][L]), pct(by_len[L])] for L in TEST_LENGTHS]
print("\n" + table(["长度", "无注意力(第6章)", "加性(第6章)", "Transformer"], rows))

# 与第 6 章完全相同的 32 字七绝，逐字贪心倒背并录下每步交叉注意力
poem = next(p for p in load_poems("test", {"七绝"}) if len(p["text"]) == 32)
text = poem["text"]
want = text[::-1]
src = torch.tensor([v.encode(text)], device=dev)
ids, steps = model.generate(src, v.bos, topk=8, return_attn=True)
got = v.decode(ids)
wrong = sum(c != w for c, w in zip(got, want))
marked = "".join(c if c == w else f"[{c}]" for c, w in zip(got, want))
print(f"\n32 字七绝倒背：")
print(f"原文：{text}")
print(f"应背：{want}")
print(f"背出：{marked}（错 {wrong} 个字）")

rec = Rec(__file__)
rec.curve("acc", "倒背任务的逐字准确率和长度",
          [{"name": "没有注意力（第 6 章）", "x": TEST_LENGTHS, "y": [ch06["没有注意力"][L] for L in TEST_LENGTHS]},
           {"name": "加性注意力（第 6 章）", "x": TEST_LENGTHS, "y": [ch06["加性注意力"][L] for L in TEST_LENGTHS]},
           {"name": "Transformer（本章）", "x": TEST_LENGTHS, "y": [by_len[L] for L in TEST_LENGTHS]}],
          x={"label": "要倒背的字数"}, y={"label": "逐字准确率", "min": 0, "max": 1},
          note="每个长度 200 段测试集文字，老师强制逐字统计；第 6 章曲线取自 6_2_recite_attention")

gen_steps = []
for s, c, w in zip(steps, got, want):
    info = "写对" if c == w else f"写错（应为“{w}”）"
    gen_steps.append({"cands": [[v.itos[i], pr] for i, pr in s["cands"]],
                      "chosen": c, "attn": s["attn"], "info": info})
rec.gen("gen", "倒背一首 32 字七绝：逐字生成与交叉注意力",
        prompt=list(text) + ["→"], src=list(text), steps=gen_steps,
        src_label="原文", note="贪心解码，注意力为 4 层 4 头交叉注意力的平均")
rec.save()
