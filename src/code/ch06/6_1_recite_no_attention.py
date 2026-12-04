# timeout: 900
"""倒背一段诗：没有注意力的 seq2seq 能背多长？

编码器读完整段后只留下一个向量，解码器靠它把整段倒着写出来。
"""
import torch

from common.paths import ckpt
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import Timer, count_params, device, fmt_count
from seq2seq import evaluate, recite_pairs, train

LENGTHS = list(range(4, 41))                 # 训练时混合 4–40 个字
TEST_LENGTHS = [5, 10, 15, 20, 25, 30, 35, 40]

v, dev = vocab(), device()
train_data = recite_pairs("train", LENGTHS, 6000, seed=1)
val_data = recite_pairs("val", LENGTHS, 40, seed=2)
test_data = recite_pairs("test", TEST_LENGTHS, 200, seed=3)
print(f"训练 {len(train_data)} 段，测试 {len(test_data)} 段（每个长度 200 段）")

with Timer() as t:
    model, curve = train("none", train_data, val_data, steps=3000, dev=dev, log_every=250)
print(f"没有注意力：参数 {fmt_count(count_params(model))}，训练 3000 步用了 {t.seconds:.0f} 秒")

# 逐字准确率：老师强制下，每个位置猜对的比例，按长度汇总
_, acc = evaluate(model, test_data, dev, v.bos)
by_len = {L: sum(a for (n, _), a in acc.items() if n == L) / L for L in TEST_LENGTHS}
print("长度  逐字准确率")
for L in TEST_LENGTHS:
    print(f"{L:4d}  {by_len[L]:.1%}")

# 让它真的倒背一首七绝（含标点 32 个字），错字用 [ ] 标出
poem = next(p for p in load_poems("test", {"七绝"}) if len(p["text"]) == 32)
src = torch.tensor([v.encode(poem["text"])], device=dev)
ids, _ = model.generate(src, v.bos)
want = poem["text"][::-1]
got = v.decode(ids)
marked = "".join(c if c == w else f"[{c}]" for c, w in zip(got, want))
print(f"原文：{poem['text']}")
print(f"应背：{want}")
wrong = [c for c, w in zip(got, want) if c != w]
print(f"背出：{marked}（错 {len(wrong)} 个字）")
print(f"错字里有 {sum(c in poem['text'] for c in wrong)} 个是这首诗里本来就有的字")
for a in range(0, 32, 8):
    print(f"第 {a + 1:2d}–{a + 8:2d} 个字：对 {sum(c == w for c, w in zip(got[a:a + 8], want[a:a + 8]))} 个")

torch.save({"model": model.state_dict(), "curve": curve, "acc": by_len}, ckpt("ch06/recite_none.pt"))

rec = Rec(__file__)
rec.bar("acc_by_len", "倒背的逐字准确率（没有注意力）", [f"{L} 字" for L in TEST_LENGTHS],
        [{"name": "没有注意力", "values": [by_len[L] for L in TEST_LENGTHS]}],
        y={"label": "逐字准确率", "percent": True, "min": 0, "max": 1},
        note="每个长度 200 段测试集文字；老师强制下逐字统计")
rec.save()
