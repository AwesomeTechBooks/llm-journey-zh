# timeout: 900
"""回到对句：上句→下句。同样的模型，分别不用注意力、用加性注意力、用点积注意力。"""
import torch

from common.paths import ckpt
from common.poems import couplets, sample, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count
from seq2seq import encode_pairs, evaluate, train

KINDS = {"none": "没有注意力", "additive": "加性注意力", "dot": "点积注意力"}
STEPS = 2000

v, dev = vocab(), device()
train_data = encode_pairs(couplets("train"), v)
val_data = encode_pairs(couplets("val"), v)
test_pairs = couplets("test")
test_data = encode_pairs(test_pairs, v)
print(f"训练 {len(train_data)} 对，验证 {len(val_data)} 对，测试 {len(test_data)} 对")

curves, rows, models = {}, [], {}
for kind, label in KINDS.items():
    model, curve = train(kind, train_data, val_data, steps=STEPS, dev=dev)
    test_loss, _ = evaluate(model, test_data, dev, v.bos)
    best = min(l for _, l in curve)
    rows.append([label, fmt_count(count_params(model)), round(best, 3), round(test_loss, 3)])
    curves[label] = curve
    models[label] = model
    torch.save({"model": model.state_dict(), "curve": curve}, ckpt(f"ch06/couplet_{kind}.pt"))

print("模型        参数   最好验证损失  测试损失")
for r in rows:
    print(f"{r[0]:8s} {r[1]:>6s} {r[2]:12.3f} {r[3]:9.3f}")

# 同几个上句，三个模型各自贪心写出的下句（取律诗中间两联，按格律要对仗）
picks = sample([p for p in test_pairs if p["form"] in ("五律", "七律") and p["lian"] in (1, 2)], 4, seed=7)
for p in picks:
    src = torch.tensor([v.encode(p["src"])], device=dev)
    outs = [v.decode(models[label].generate(src, v.bos)[0]) for label in KINDS.values()]
    print(f"{p['src']} | 原诗：{p['tgt']} | " + " / ".join(outs))

rec = Rec(__file__)
rec.curve("val_loss", "对句任务的验证集损失",
          [{"name": label, "x": [s for s, _ in c], "y": [l for _, l in c]} for label, c in curves.items()],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"})
rec.table("summary", "三个模型的比较", ["模型", "参数", "最好验证损失", "测试损失"], rows,
          align=["l", "r", "r", "r"])
rec.save()
