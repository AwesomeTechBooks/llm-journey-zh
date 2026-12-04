# needs: ch06/6_3_couplet_train
"""对仗的两句之间，注意力是怎么对齐的？"""
import torch

from common.paths import ckpt
from common.poems import couplets, sample, vocab
from common.rec import Rec
from common.train import device
from seq2seq import Seq2Seq

v, dev = vocab(), device()
model = Seq2Seq(len(v), "additive").to(dev)
model.load_state_dict(torch.load(ckpt("ch06/couplet_additive.pt"))["model"])
model.eval()


@torch.no_grad()
def attention(src, tgt):
    """老师强制：写原诗下句的每个字时，注意力落在上句哪里。返回 [下句长度][上句长度]。"""
    s = torch.tensor([v.encode(src)], device=dev)
    t = torch.tensor([v.encode(tgt)], device=dev)
    return model(s, t, v.bos)[1][0]


test = [p for p in couplets("test") if p["form"] in ("五律", "七律")]
paired = [p for p in test if p["lian"] in (1, 2)]          # 颔联、颈联：格律要求对仗
unpaired = [p for p in test if p["lian"] in (0, 3)]        # 首联、尾联：一般不要求

# 1. 热力图：六个对仗联
samples = []
for p in sample(paired, 6, seed=11):
    a = attention(p["src"], p["tgt"])
    samples.append({"name": f"{p['src']}／{p['tgt']}", "rows": list(p["tgt"]), "cols": list(p["src"]),
                    "values": a.tolist()})
rec = Rec(__file__)
rec.heat("align", "对仗联的注意力权重（写原诗下句时）", samples,
         row_label="下句的字", col_label="上句", range=[0, 1], samples_label="诗句")


# 2. 统计：写第 i 个字时，落在上句第 i 个字上的权重
def same_position(pairs):
    w, hit, n = 0.0, 0, 0
    for p in pairs:
        a = attention(p["src"], p["tgt"])
        L = a.shape[0]
        w += a.diagonal().sum().item()
        hit += (a.argmax(-1) == torch.arange(L, device=dev)).sum().item()
        n += L
    return w / n, hit / n


stats = {"对仗联（颔联、颈联）": same_position(paired), "非对仗联（首联、尾联）": same_position(unpaired)}
print(f"律诗测试集：对仗联 {len(paired)} 对，非对仗联 {len(unpaired)} 对")
print("                        同位置权重  最大权重落在同位置")
for name, (w, h) in stats.items():
    print(f"{name:12s} {w:10.3f} {h:12.1%}")
print("（作为参照：五言平均分配时每个位置 0.200，七言 0.143）")
rec.bar("same_pos", "写第 i 个字时落在上句第 i 个字上的权重", list(stats),
        [{"name": "平均权重", "values": [w for w, _ in stats.values()]},
         {"name": "最大权重在同位置的比例", "values": [h for _, h in stats.values()]}],
        y={"label": "比例", "percent": True, "min": 0, "max": 1},
        note="律诗测试集，老师强制，逐字平均")

# 3. 逐字生成的回放：每一步的候选和注意力
p = sample([q for q in paired if len(q["src"]) == 7], 1, seed=3)[0]
ids, steps = model.generate(torch.tensor([v.encode(p["src"])], device=dev), v.bos, topk=8)
out = v.decode(ids)
print(f"上句：{p['src']}  原诗下句：{p['tgt']}  模型写出：{out}")
rec.gen("decode", "逐字写下句：候选和注意力", prompt=list(p["src"]) + ["→"], src=list(p["src"]),
        steps=[{"cands": [[v.itos[i], pr] for i, pr in s["cands"]], "chosen": c, "attn": s["attn"]}
               for s, c in zip(steps, out)],
        note="贪心解码，每步显示概率最高的 8 个字", src_label="上句")
rec.save()
