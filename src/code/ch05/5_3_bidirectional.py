# timeout: 300
# needs: ch05/5_1_seq2seq
"""5.3 单向和双向编码器：解码器接口不变，只换读上句的方向。"""
import torch

from common.fmt import pct, table
from common.paths import ckpt
from common.poems import couplets, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all
from seq2seq import Seq2Seq, accuracy, encode_pairs, evaluate, train_model

STEPS = 2000
v, dev = vocab(), device()
train_data = encode_pairs(couplets("train"), v)
val_data = encode_pairs(couplets("val"), v)
test_pairs = couplets("test")
test_data = encode_pairs(test_pairs, v)
test5 = encode_pairs(couplets("test", lengths=(5,)), v)
test7 = encode_pairs(couplets("test", lengths=(7,)), v)

saved = torch.load(ckpt("ch05/couplet_bi.pt"), map_location=dev, weights_only=False)
bi = Seq2Seq(len(v)).to(dev)
bi.load_state_dict(saved["model"])
bi_loss, _ = evaluate(bi, test_data, dev, v.bos)
bi_acc, _ = accuracy(bi, test_data, dev, v.bos)
bi5, _ = accuracy(bi, test5, dev, v.bos)
bi7, _ = accuracy(bi, test7, dev, v.bos)

seed_all(0)
bi_init = Seq2Seq(len(v)).to(dev)
seed_all(1)
uni = Seq2Seq(len(v), bidirectional=False).to(dev)
uni.load_state_dict(bi_init.state_dict(), strict=False)   # 共有参数从同一个初始化拷贝
del bi_init
hist = train_model(uni, train_data, val_data, STEPS, dev)
uni_loss, _ = evaluate(uni, test_data, dev, v.bos)
uni_acc, _ = accuracy(uni, test_data, dev, v.bos)
uni5, _ = accuracy(uni, test5, dev, v.bos)
uni7, _ = accuracy(uni, test7, dev, v.bos)
best = hist["best"]
print(f"单向 GRU：参数 {fmt_count(count_params(uni))}，最好验证损失 {best['val']:.3f}，训练 {STEPS} 步用了 {hist['seconds']:.0f} 秒")
print(f"双向模型沿用 5_1 的参数：{fmt_count(count_params(bi))}")

header = ["方向", "参数", "测试损失", "准确率"]
rows = [["单向", fmt_count(count_params(uni)), f"{uni_loss:.3f}", pct(uni_acc)],
        ["双向", fmt_count(count_params(bi)), f"{bi_loss:.3f}", pct(bi_acc)]]
print(table(header, rows))
print(f"五言：单向 {uni5:.1%}，双向 {bi5:.1%}；七言：单向 {uni7:.1%}，双向 {bi7:.1%}")

rec = Rec(__file__)
rec.table("compare", "单向和双向编码器的比较", header, rows, align=["l", "r", "r", "r"],
          note=f"同一测试集 {len(test_pairs)} 对，老师强制；五言、七言的逐字准确率见正文")
rec.save()
