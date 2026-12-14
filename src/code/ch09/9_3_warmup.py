# timeout: 600
"""9.5：原版配方消融——warmup × 标签平滑（Post-LN 6+6 层编码器-解码器，4 组对照）。"""
from collections import Counter
import math

from common.fmt import pct, table
from common.poems import couplets, vocab
from common.rec import Rec
from common.train import Timer, count_params, device, fmt_count, seed_all
from transformer import Seq2SeqTransformer, encode_pairs, train_seq2seq

STEPS = 600
BATCH_SIZE = 256
LR = 1.2e-3
WARMUP = 150
LOG_EVERY = 50
N_LAYER = 6
D = 128
N_HEAD = 4
D_FF = 512

GROUPS = [
    ("有预热 + 无平滑", WARMUP, 0.0),
    ("有预热 + 平滑 0.1", WARMUP, 0.1),
    ("无预热 + 无平滑", 0, 0.0),
    ("无预热 + 平滑 0.1", 0, 0.1),
]

def unigram_val_loss(train_data, val_data, vocab_size, alpha=1.0):
    """在训练集下句上统计 1-gram 字频（加 alpha 平滑），在验证集下句上算平均交叉熵。"""
    cnt = Counter(tok for _, tgt in train_data for tok in tgt)
    denom = sum(cnt.values()) + alpha * vocab_size
    nll, n = 0.0, 0
    for _, tgt in val_data:
        for tok in tgt:
            nll -= math.log((cnt[tok] + alpha) / denom)
            n += 1
    return nll / n


v, dev = vocab(), device()
train_data = encode_pairs(couplets("train"), v)
val_data = encode_pairs(couplets("val"), v)
unigram_nll = unigram_val_loss(train_data, val_data, len(v))

series, rows = [], []
n_params = None
with Timer() as total_t:
    for label, wu, ls in GROUPS:
        seed_all(0)
        model = Seq2SeqTransformer(len(v), d=D, n_head=N_HEAD, n_layer=N_LAYER, d_ff=D_FF, dropout=0.1).to(dev)
        n_params = count_params(model)
        hist = train_seq2seq(model, train_data, val_data, steps=STEPS, dev=dev, bos=v.bos,
                             batch_size=BATCH_SIZE, lr=LR, warmup=wu, schedule="cosine",
                             label_smoothing=ls, betas=(0.9, 0.98), eps=1e-9,
                             clip=None, log_every=LOG_EVERY, seed=0)
        xs = [s for s, _, _ in hist["val"]]
        ys = [vl for _, vl, _ in hist["val"]]
        series.append({"name": label, "x": xs, "y": ys})
        tr_last = hist["train"][-1][1] if hist["train"] else float("nan")
        last_vl = ys[-1]
        best_va = max(va for _, _, va in hist["val"])
        status = "发散" if hist["diverged"] else round(last_vl, 3)
        rows.append([label,
                     round(tr_last, 3) if tr_last == tr_last else "—",
                     status, pct(best_va)])

print(f"Post-LN {N_LAYER}+{N_LAYER} 层（d={D}，{N_HEAD} 头）：参数 {fmt_count(n_params)}，"
      f"4 组各 {STEPS} 步，合计用 {total_t.seconds:.1f} 秒")
print(f"优化器：Adam(lr={LR}, beta2=0.98, eps=1e-9)，不裁剪梯度；验证损失均为无平滑交叉熵")
print(f"验证集 1-gram 字频基线（加 1 平滑）：交叉熵 {unigram_nll:.3f} nat\n")
cols = ["组别", "末段训练损失", "验证损失(nat)", "最好逐字准确率"]
print(table(cols, rows, align=["l", "r", "r", "r"]))

rec = Rec(__file__)
rec.curve("loss", "warmup 与标签平滑消融：验证集交叉熵", series,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
          marks=[{"x": WARMUP, "label": "预热结束"}],
          note=f"Post-LN {N_LAYER}+{N_LAYER} 层，Adam beta2=0.98；验证集统一按无平滑交叉熵计算")
rec.table("summary", "warmup 与标签平滑 4 组对照",
          cols, rows, align=["l", "r", "r", "r"],
          note=f"每组 {STEPS} 步；验证损失为第 {STEPS} 步（亦为全程最低）的无平滑交叉熵，与困惑度直接对应")
rec.save()
