# needs: ch06/6_3_couplet_train
"""加性和点积两种打分方式：对齐像不像、各花多少时间、序列变长时代价怎么涨。"""
import torch
import torch.nn.functional as F

from common.paths import ckpt
from common.poems import couplets, sample, vocab
from common.rec import Rec
from common.train import Timer, device
from seq2seq import Seq2Seq

v, dev = vocab(), device()
models = {}
for kind, label in (("additive", "加性注意力"), ("dot", "点积注意力")):
    m = Seq2Seq(len(v), kind).to(dev)
    m.load_state_dict(torch.load(ckpt(f"ch06/couplet_{kind}.pt"))["model"])
    models[label] = m.eval()

# 1. 同样几联，两种打分方式的注意力并排切换
test = [p for p in couplets("test") if p["form"] in ("五律", "七律") and p["lian"] in (1, 2)]
samples = []
entropy = {label: [] for label in models}
for p in sample(test, 300, seed=5):
    s = torch.tensor([v.encode(p["src"])], device=dev)
    t = torch.tensor([v.encode(p["tgt"])], device=dev)
    mats = []
    with torch.no_grad():
        for label, m in models.items():
            a = m(s, t, v.bos)[1][0]
            mats.append(a.tolist())
            entropy[label] += (-(a * a.clamp_min(1e-9).log()).sum(-1)).tolist()
    if len(samples) < 4:
        samples.append({"name": f"{p['src']}／{p['tgt']}", "rows": list(p["tgt"]), "cols": list(p["src"]), "values": mats})
rec = Rec(__file__)
rec.heat("compare", "加性和点积注意力的权重", samples, slices=list(models),
         row_label="下句的字", col_label="上句", range=[0, 1], samples_label="诗句", slices_label="打分方式")
print("每一行注意力的平均熵（nat，越小越集中；七言平均分配是 1.946，五言是 1.609）")
for label, e in entropy.items():
    print(f"  {label}：{sum(e) / len(e):.3f}")


# 2. 只算注意力那一步要多久：一批 256 句、上句 S 个位置、解码 T 步
def time_attention(kind, S, T=7, B=256, reps=30):
    m = Seq2Seq(len(v), kind).to(dev).eval()
    H = torch.randn(B, S, 512, device=dev)
    s = torch.randn(B, 512, device=dev)
    with torch.no_grad():
        for _ in range(3):
            m.attn(s, H)
        with Timer() as t:
            for _ in range(reps):
                for _ in range(T):
                    m.attn(s, H)
    return t.seconds / reps * 1000


print("注意力打分（一批 256 句、解码 7 步）的耗时，毫秒：")
print("  上句长度  加性    点积")
lengths = [8, 16, 32, 64, 128, 256]
cost = {"additive": [], "dot": []}
for S in lengths:
    for kind in cost:
        cost[kind].append(time_attention(kind, S))
    print(f"  {S:6d} {cost['additive'][-1]:7.2f} {cost['dot'][-1]:7.2f}")
rec.curve("cost", "注意力打分的耗时和上句长度",
          [{"name": "加性注意力", "x": lengths, "y": cost["additive"]},
           {"name": "点积注意力", "x": lengths, "y": cost["dot"]}],
          x={"label": "上句长度 S", "log": True}, y={"label": "毫秒", "log": True},
          note="一批 256 句、解码 7 步，本机 RTX 5060 笔记本 GPU，30 次平均")
rec.save()
