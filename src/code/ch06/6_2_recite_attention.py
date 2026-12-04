# timeout: 900
# needs: ch06/6_1_recite_no_attention
"""同一个倒背任务，解码器每一步可以回头看编码器的每个位置（加性注意力）。"""
import torch

from common.paths import ckpt
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import Timer, count_params, device, fmt_count
from seq2seq import Seq2Seq, evaluate, recite_pairs, train

LENGTHS = list(range(4, 41))
TEST_LENGTHS = [5, 10, 15, 20, 25, 30, 35, 40]

v, dev = vocab(), device()
train_data = recite_pairs("train", LENGTHS, 6000, seed=1)        # 和 6_1 完全相同的数据
val_data = recite_pairs("val", LENGTHS, 40, seed=2)
test_data = recite_pairs("test", TEST_LENGTHS, 200, seed=3)

with Timer() as t:
    model, curve = train("additive", train_data, val_data, steps=3000, dev=dev, log_every=250)
print(f"加性注意力：参数 {fmt_count(count_params(model))}，训练 3000 步用了 {t.seconds:.0f} 秒")
torch.save({"model": model.state_dict(), "curve": curve}, ckpt("ch06/recite_additive.pt"))

base = torch.load(ckpt("ch06/recite_none.pt"))
_, acc = evaluate(model, test_data, dev, v.bos)
by_len = {L: sum(a for (n, _), a in acc.items() if n == L) / L for L in TEST_LENGTHS}
print("长度  没有注意力  加性注意力")
for L in TEST_LENGTHS:
    print(f"{L:4d}  {base['acc'][L]:10.1%}  {by_len[L]:10.1%}")

rec = Rec(__file__)
rec.curve("acc_by_len", "倒背的逐字准确率和长度",
          [{"name": "没有注意力", "x": TEST_LENGTHS, "y": [base["acc"][L] for L in TEST_LENGTHS]},
           {"name": "加性注意力", "x": TEST_LENGTHS, "y": [by_len[L] for L in TEST_LENGTHS]}],
          x={"label": "要倒背的字数"}, y={"label": "逐字准确率", "min": 0, "max": 1})
rec.curve("val_loss", "训练过程中的验证集损失",
          [{"name": "没有注意力", "x": [s for s, _ in base["curve"]], "y": [l for _, l in base["curve"]]},
           {"name": "加性注意力", "x": [s for s, _ in curve], "y": [l for _, l in curve]}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）", "log": True})

# 注意力权重：倒背几段不同长度的诗，每一行是“写第 i 个字时看原文哪里”
model.eval()
samples = []
poems = load_poems("test", {"五绝", "七绝"})
wujue = [p["text"] for p in poems if p["form"] == "五绝" and len(p["text"]) == 24]
picks = [wujue[1][:10],                  # 另一首五绝的前两句
         wujue[0],                       # 一首五绝，含标点 24 个字
         next(p["text"] for p in poems if p["form"] == "七绝" and len(p["text"]) == 32)]   # 6_1 背错的那首
for text in picks:
    src = torch.tensor([v.encode(text)], device=dev)
    ids, steps = model.generate(src, v.bos)
    out = v.decode(ids)
    print(f"{len(text)} 字：{text} → {out}（{'全对' if out == text[::-1] else '有错'}）")
    samples.append({"name": f"{len(text)} 字", "rows": list(out), "cols": list(text),
                    "values": [s["attn"] for s in steps]})
rec.heat("align", "倒背时的注意力权重", samples, row_label="正在写的字", col_label="原文",
         range=[0, 1])
rec.save()
