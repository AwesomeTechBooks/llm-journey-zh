# timeout: 240
# needs: ch05/5_1_seq2seq
"""5.4 贪心和束搜索：固定长度解码 500 个测试上句，比整句概率、逐字准确率和多样性。"""
import torch

from common.fmt import pct, table
from common.paths import ckpt
from common.poems import couplets, sample, vocab
from common.rec import Rec
from common.train import device
from seq2seq import Seq2Seq, beam_search, steps_for_prefix

v, dev = vocab(), device()
pairs = sample(couplets("test"), 500, seed=5)
saved = torch.load(ckpt("ch05/couplet_bi.pt"), map_location=dev, weights_only=False)
model = Seq2Seq(len(v)).to(dev)
model.load_state_dict(saved["model"])
model.eval()

rows, gen = [], None
for width in (1, 3, 5):
    nll, hit, outs = 0.0, 0, set()
    for p in pairs:
        src = torch.tensor([v.encode(p["src"])], device=dev)
        ids, score = beam_search(model, src, v.bos, width, len(p["tgt"]))
        nll -= score
        hit += sum(a == b for a, b in zip(ids, v.encode(p["tgt"])))
        outs.add(tuple(ids))
        if width == 5 and gen is None and len(p["src"]) == 7:
            gen = (p, ids)
    nll /= len(pairs)
    chars = sum(len(p["tgt"]) for p in pairs)
    rows.append([f"B={width}", f"{nll:.2f}", pct(hit / chars), len(outs)])
    print(f"B={width}：平均负对数概率 {nll:.2f}，逐字准确率 {hit / chars:.1%}，不同输出 {len(outs)} 条")

header = ["束宽", "平均负对数概率", "逐字准确率", "不同输出数"]
print(table(header, rows))

p, ids = gen
prompt = list(p["src"]) + ["→"]
steps = steps_for_prefix(model, torch.tensor([v.encode(p["src"])], device=dev), ids, v.bos, v)
print(f"例子：{p['src']} → {v.decode(ids)}（原诗 {p['tgt']}，B=5）")

rec = Rec(__file__)
rec.table("beam", "贪心和束搜索的比较", header, rows, align=["l", "r", "r", "r"],
          note=f"{len(pairs)} 个测试上句，固定长度解码；对数概率取了负号")
rec.gen("gen", "B=5 写下句", prompt, steps, note="固定长度；每步显示概率最高的 6 个字")
rec.save()
