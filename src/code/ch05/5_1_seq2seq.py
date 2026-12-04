# timeout: 300
"""5.1 编码器-解码器：双向 GRU 读上句，GRU 从 <bos> 开始写下句。"""
import torch

from common.paths import ckpt
from common.poems import couplets, sample, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all
from seq2seq import Seq2Seq, accuracy, encode_pairs, evaluate, generate, steps_as_text, train_model

STEPS = 2000
v, dev = vocab(), device()
train_data = encode_pairs(couplets("train"), v)
val_data = encode_pairs(couplets("val"), v)
test_pairs = couplets("test")
test_data = encode_pairs(test_pairs, v)
print(f"训练 {len(train_data)} 对，验证 {len(val_data)} 对，测试 {len(test_data)} 对")

seed_all(0)
model = Seq2Seq(len(v)).to(dev)
hist = train_model(model, train_data, val_data, STEPS, dev)
test_loss, _ = evaluate(model, test_data, dev, v.bos)
test_acc, _ = accuracy(model, test_data, dev, v.bos)
acc5, _ = accuracy(model, encode_pairs(couplets("test", lengths=(5,)), v), dev, v.bos)
acc7, _ = accuracy(model, encode_pairs(couplets("test", lengths=(7,)), v), dev, v.bos)
best = hist["best"]
print(f"双向 GRU：参数 {fmt_count(count_params(model))}，训练 {STEPS} 步用了 {hist['seconds']:.0f} 秒")
print(f"最好验证损失 {best['val']:.3f}（第 {best['step']} 步），测试损失 {test_loss:.3f}")
print(f"测试集逐字准确率 {test_acc:.1%}（五言 {acc5:.1%}，七言 {acc7:.1%}）")

picks = sample(test_pairs, 5, seed=11)
print("上句 | 原诗下句 | 模型写的")
gen_steps = None
for i, p in enumerate(picks):
    src = torch.tensor([v.encode(p["src"])], device=dev)
    ids, steps = generate(model, src, v.bos)
    if i == 0:
        gen_steps = steps
    print(f"{p['src']} | {p['tgt']} | {v.decode(ids)}")

torch.save({"model": model.state_dict(),
            "curve": hist["val"],
            "best": {"step": best["step"], "val": best["val"]},
            "config": {"emb": 256, "hid": 256, "bidirectional": True}},
           ckpt("ch05/couplet_bi.pt"))

p = picks[0]
rec = Rec(__file__)
rec.curve("loss", "对句任务的验证集损失",
          [{"name": "双向 GRU", "x": [s for s, _ in hist["val"]], "y": [l for _, l in hist["val"]]}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
          marks=[{"x": best["step"], "label": "最好验证损失"}],
          note=f"本机一次运行，验证集 {len(val_data)} 对")
rec.gen("gen", "逐字写下句", list(p["src"]) + ["→"], steps_as_text(gen_steps, v),
        note="贪心解码，每步显示概率最高的 6 个字")
rec.save()
