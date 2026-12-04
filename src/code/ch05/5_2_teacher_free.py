# timeout: 180
# needs: ch05/5_1_seq2seq
"""5.2 老师强制和自由生成：同一个模型，换一下每一步的输入。"""
import torch

from common.fmt import pct, table
from common.paths import ckpt
from common.poems import couplets, sample, vocab
from common.rec import Rec
from common.train import device
from seq2seq import Seq2Seq, accuracy, encode_pairs, generate, steps_as_text

v, dev = vocab(), device()
test_pairs = couplets("test")
test_data = encode_pairs(test_pairs, v)
data = torch.load(ckpt("ch05/couplet_bi.pt"), map_location=dev, weights_only=False)
model = Seq2Seq(len(v)).to(dev)
model.load_state_dict(data["model"])
model.eval()

teacher, t_pos = accuracy(model, test_data, dev, v.bos, free=False)
free, f_pos = accuracy(model, test_data, dev, v.bos, free=True)
print(f"双向模型，测试集 {len(test_pairs)} 对")
header = ["模式", "总准确率"] + [f"第 {i + 1} 字" for i in range(7)]
rows = [["老师强制", pct(teacher)] + [pct(t_pos[i]) for i in range(7)],
        ["自由生成", pct(free)] + [pct(f_pos[i]) for i in range(7)]]
print(table(header, rows))

picks = sample(test_pairs, 3, seed=3)
print("上句 | 原诗下句 | 自由生成")
gen_steps = None
for i, p in enumerate(picks):
    src = torch.tensor([v.encode(p["src"])], device=dev)
    ids, steps = generate(model, src, v.bos)
    if i == 0:
        gen_steps = steps
    print(f"{p['src']} | {p['tgt']} | {v.decode(ids)}")

p = picks[0]
rec = Rec(__file__)
rec.curve("acc", "老师强制和自由生成的逐位置准确率",
          [{"name": "老师强制", "x": list(range(1, 8)), "y": [100 * t_pos[i] for i in range(7)]},
           {"name": "自由生成", "x": list(range(1, 8)), "y": [100 * f_pos[i] for i in range(7)]}],
          x={"label": "下句的第几个字"}, y={"label": "逐字准确率（%）", "min": 0},
          note="位置 6、7 只有七言；自由生成用自己上一步的输出当前缀")
rec.gen("gen", "自由生成的一个例子", list(p["src"]) + ["→"], steps_as_text(gen_steps, v),
        note="贪心解码，每步显示概率最高的 6 个字；原诗下句：临流疑映绮霞层")
rec.save()
