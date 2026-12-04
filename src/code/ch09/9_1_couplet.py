# timeout: 600
"""9.2 & 9.4：原版编码器-解码器 Transformer 做对句，与第 6 章 GRU 对比，并记录 4 层交叉注意力。"""
import json
import math
import re

import torch
import torch.nn.functional as F

from common.fmt import pct, table
from common.paths import CODE
from common.poems import couplets, sample, vocab
from common.rec import Rec
from common.train import Timer, count_params, device, fmt_count, seed_all
from transformer import Seq2SeqTransformer, encode_pairs, evaluate, train_seq2seq

STEPS = 2000
BATCH_SIZE = 256
LR = 1e-3
WARMUP = 200
LOG_EVERY = 200


def read_ch06():
    """从第 6 章的输出与录制里读取对照数字，不重跑第 6 章。"""
    out_text = (CODE / "ch06/6_3_couplet_train.out").read_text(encoding="utf-8")
    rows = []
    for line in out_text.splitlines():
        m = re.match(r"^(没有注意力|加性注意力|点积注意力)\s+(\S+)\s+([0-9.]+)\s+([0-9.]+)$", line.strip())
        if m:
            rows.append([f"{m.group(1)}（第 6 章）", m.group(2), float(m.group(3)), float(m.group(4))])
    rec_data = json.loads((CODE / "ch06/6_3_couplet_train.rec.json").read_text(encoding="utf-8"))
    series = rec_data["views"]["val_loss"]["series"]
    return rows, series


def bench_step_speed(tf_model, v, dev, batch_size=64, iters=10):
    """同精度（bf16）、同批大小、同损失下，对比第 6 章点积注意力 GRU 与本章 Transformer 的单步前向+反向耗时。"""
    from ch06.seq2seq import Seq2Seq
    if dev == "cuda":
        torch.cuda.empty_cache()
    gru_model = Seq2Seq(len(v), attn="dot", emb=256, hid=256).to(dev)

    def measure(m, src, tgt):
        m.train()
        m.zero_grad(set_to_none=True)
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg, _ = m(src, tgt, v.bos)
                loss = F.cross_entropy(lg.float().flatten(0, 1), tgt.flatten())
            loss.backward()
            m.zero_grad(set_to_none=True)
            del lg, loss
        with Timer() as tm:
            for _ in range(iters):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    lg, _ = m(src, tgt, v.bos)
                    loss = F.cross_entropy(lg.float().flatten(0, 1), tgt.flatten())
                loss.backward()
                m.zero_grad(set_to_none=True)
                del lg, loss
        return tm.seconds * 1000 / iters

    results = []
    for L in (7, 40, 128):
        src = torch.randint(4, len(v), (batch_size, L), device=dev)
        tgt = torch.randint(4, len(v), (batch_size, L), device=dev)
        gru_ms = measure(gru_model, src, tgt)
        if dev == "cuda":
            torch.cuda.empty_cache()
        tf_ms = measure(tf_model, src, tgt)
        if dev == "cuda":
            torch.cuda.empty_cache()
        results.append((L, gru_ms, tf_ms))
    del gru_model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return results


@torch.no_grad()
def cross_attn_stats(model, pairs, v, dev):
    """统计每层和 4 层平均交叉注意力的同位置权重、最大权重命中率和平均熵。"""
    model.eval()
    n_layer = len(model.dec)
    w_sum = [0.0] * (n_layer + 1)
    hit_sum = [0] * (n_layer + 1)
    ent_sum = [0.0] * (n_layer + 1)
    total = 0
    for p in pairs:
        s = torch.tensor([v.encode(p["src"])], device=dev)
        t = torch.tensor([v.encode(p["tgt"])], device=dev)
        _, atts = model(s, t, v.bos, return_attn=True)
        layer_mats = [a[0].mean(0) for a in atts]                     # 每层多头平均 [L, L]
        avg_mat = torch.stack(layer_mats).mean(0)                     # 4 层平均 [L, L]
        L = avg_mat.shape[0]
        idx = torch.arange(L, device=dev)
        for i, m in enumerate(layer_mats + [avg_mat]):
            w_sum[i] += m.diagonal().sum().item()
            hit_sum[i] += int((m.argmax(-1) == idx).sum().item())
            ent = -(m * m.clamp_min(1e-9).log()).sum(-1).sum().item()
            ent_sum[i] += ent
        total += L
    return [(w_sum[i] / total, hit_sum[i] / total, ent_sum[i] / total) for i in range(n_layer + 1)]


v, dev = vocab(), device()
train_data = encode_pairs(couplets("train"), v)
val_data = encode_pairs(couplets("val"), v)
test_pairs = couplets("test")
test_data = encode_pairs(test_pairs, v)
print(f"训练 {len(train_data)} 对，验证 {len(val_data)} 对，测试 {len(test_data)} 对")

seed_all(0)
model = Seq2SeqTransformer(len(v), d=256, n_head=4, n_layer=4, d_ff=1024, dropout=0.1).to(dev)
n_params = count_params(model)

with Timer() as t:
    hist = train_seq2seq(model, train_data, val_data, steps=STEPS, dev=dev, bos=v.bos,
                         batch_size=BATCH_SIZE, lr=LR, warmup=WARMUP, schedule="cosine",
                         log_every=LOG_EVERY, seed=0)

test_loss, test_acc, _ = evaluate(model, test_data, dev, v.bos)
best_val = min(vl for _, vl, _ in hist["val"])
tok_per_step = hist["tokens"] // max(1, hist["steps"])
print(f"Transformer（4+4 层，d=256，4 头）：参数 {fmt_count(n_params)}，"
      f"训练 {STEPS} 步用 {t.seconds:.1f} 秒，每步约 {tok_per_step} token")
print(f"测试损失 {test_loss:.3f}，测试逐字准确率 {pct(test_acc)}")

ch06_rows, ch06_series = read_ch06()
all_rows = ch06_rows + [["Transformer（本章）", fmt_count(n_params), round(best_val, 3), round(test_loss, 3)]]
print("\n" + table(["模型", "参数", "最好验证损失", "测试损失"], all_rows, align=["l", "r", "r", "r"]))

# 短句 vs 长句的单步耗时对比（不计入训练耗时）
speed_rows = bench_step_speed(model, v, dev, batch_size=64)
print("\n单步前向+反向耗时（均开 bf16，批 64，本机一次测量，毫秒）：")
print(table(["句长", "点积注意力 GRU", "Transformer"],
            [[f"{L} 字", round(g, 2), round(tf, 2)] for L, g, tf in speed_rows], digits=2))

# 与第 6 章同样的 4 个上句样例
print("\n对句样例（与第 6 章同 4 联）：")
picks = sample([p for p in test_pairs if p["form"] in ("五律", "七律") and p["lian"] in (1, 2)], 4, seed=7)
for p in picks:
    src = torch.tensor([v.encode(p["src"])], device=dev)
    ids, _ = model.generate(src, v.bos)
    print(f"{p['src']} | 原诗：{p['tgt']} | Transformer：{v.decode(ids)}")

# 9.4：交叉注意力统计与 3 联热力图
lvshi = [p for p in test_pairs if p["form"] in ("五律", "七律")]
paired = [p for p in lvshi if p["lian"] in (1, 2)]
unpaired = [p for p in lvshi if p["lian"] in (0, 3)]
st_paired = cross_attn_stats(model, paired, v, dev)
st_unpaired = cross_attn_stats(model, unpaired, v, dev)
names = ["第 1 层", "第 2 层", "第 3 层", "第 4 层", "4 层平均"]
stat_rows = [[names[i], round(st_paired[i][0], 3), pct(st_paired[i][1]), round(st_paired[i][2], 3),
              round(st_unpaired[i][0], 3), pct(st_unpaired[i][1])] for i in range(5)]
print(f"\n律诗测试集交叉注意力（颔/颈联 {len(paired)} 对，首/尾联 {len(unpaired)} 对）：")
print(table(["层", "颔颈同位权重", "颔颈命中率", "颔颈熵", "首尾同位权重", "首尾命中率"], stat_rows))

# 录图：loss、summary、align
rec = Rec(__file__)
tf_series = {"name": "Transformer（本章）",
             "x": [s for s, _, _ in hist["val"]],
             "y": [vl for _, vl, _ in hist["val"]]}
loss_series = [{"name": s["name"] + "（第 6 章）", "x": s["x"], "y": s["y"]} for s in ch06_series] + [tf_series]
rec.curve("loss", "对句任务的验证集损失", loss_series,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
          note="同一 20 万对训练集与 5397 对验证集；第 6 章曲线取自 6_3_couplet_train")
rec.table("summary", "对句任务：第 6 章 GRU 与本章 Transformer",
          ["模型", "参数", "最好验证损失", "测试损失"], all_rows,
          align=["l", "r", "r", "r"],
          note="测试集 5324 对，损失单位为 nat；第 6 章数字取自 6_3_couplet_train.out")

align_samples = []
model.eval()
with torch.no_grad():
    for p in sample(paired, 3, seed=11):
        s = torch.tensor([v.encode(p["src"])], device=dev)
        t = torch.tensor([v.encode(p["tgt"])], device=dev)
        _, atts = model(s, t, v.bos, return_attn=True)
        mats = [a[0].mean(0).tolist() for a in atts]                  # [4 层][L][L]
        align_samples.append({"name": f"{p['src']}／{p['tgt']}",
                              "rows": list(p["tgt"]), "cols": list(p["src"]), "values": mats})
align_samples.reverse()                                               # 把正文举例的“倚身松入汉”放在默认第 1 个
rec.heat("align", "4 层解码器的交叉注意力权重（4 头平均）", align_samples,
         row_label="下句的字", col_label="上句",
         slices=["第 1 层", "第 2 层", "第 3 层", "第 4 层"],
         slices_label="解码器层", samples_label="诗句", range=[0, 1],
         note="老师强制写原诗下句，每层对 4 个头取平均")
rec.save()
