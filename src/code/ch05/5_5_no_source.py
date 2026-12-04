# timeout: 300
# needs: ch05/5_1_seq2seq
"""5.5 弄坏它：去掉编码器，只留解码器；再把 5_1 的上句打乱。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.fmt import pct, table
from common.paths import ckpt
from common.poems import couplets, sample, vocab
from common.rec import Rec
from common.train import count_params, device, fit, fmt_count, seed_all
from seq2seq import Seq2Seq, accuracy, encode_pairs, evaluate, length_batches, shuffle_sources, to_tensors

STEPS = 2000
v, dev = vocab(), device()
train_pairs = couplets("train")
val_pairs = couplets("val")
test_pairs = couplets("test")
train_data = encode_pairs(train_pairs, v)
val_data = encode_pairs(val_pairs, v)
test_data = encode_pairs(test_pairs, v)
shuffled = shuffle_sources(test_data, seed=0)


class DecoderOnly(nn.Module):
    """没有编码器：从 <bos> 开始，只凭下句自己的前缀往下写。"""

    def __init__(self, V, emb=256, hid=512):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        self.h0 = nn.Parameter(torch.zeros(hid))
        self.dec = nn.GRUCell(emb, hid)
        self.out = nn.Linear(hid, V)

    def forward(self, tgt, bos):
        s = self.h0.expand(tgt.shape[0], -1)
        y = torch.full_like(tgt[:, 0], bos)
        logits = []
        for t in range(tgt.shape[1]):
            s = self.dec(self.emb(y), s)
            logits.append(self.out(s))
            y = tgt[:, t]
        return torch.stack(logits, 1)

    @torch.no_grad()
    def free_generate(self, tgt, bos):
        s = self.h0.expand(tgt.shape[0], -1)
        y = torch.full_like(tgt[:, 0], bos)
        out = []
        for _ in range(tgt.shape[1]):
            s = self.dec(self.emb(y), s)
            y = self.out(s).argmax(-1)
            out.append(y)
        return torch.stack(out, 1)


def target_batches(data, batch_size, seed=0):
    return length_batches([(t, t) for t in data], batch_size, seed)


@torch.no_grad()
def eval_no_source(model, targets, batch_size=512):
    model.eval()
    total, n, hit = 0.0, 0, 0
    for batch in target_batches(targets, batch_size):
        _, tgt = to_tensors(batch, dev)
        logits = model(tgt, v.bos)
        total += F.cross_entropy(logits.flatten(0, 1), tgt.flatten(), reduction="sum").item()
        n += tgt.numel()
        hit += (logits.argmax(-1) == tgt).sum().item()
    model.train()
    return total / n, hit / n


def train_no_source(model, targets, val_targets, steps):
    first = target_batches(targets, 256)
    epochs = {0: first}
    best = {"val": float("inf"), "step": -1, "state": None}
    evals = {"n": 0}

    def next_batch(step):
        ep = step // len(first)
        if ep not in epochs:
            epochs[ep] = target_batches(targets, 256, seed=ep)
        return epochs[ep][step % len(first)]

    def eval_fn(m):
        val, _ = eval_no_source(m, val_targets)
        at = evals["n"] * 200
        evals["n"] += 1
        if val < best["val"]:
            best.update(val=val, step=at,
                        state={k: t.detach().to("cpu", copy=True) for k, t in m.state_dict().items()})
        return val

    def loss_fn(m, batch):
        _, tgt = to_tensors(batch, dev)
        logits = m(tgt, v.bos)
        return F.cross_entropy(logits.flatten(0, 1), tgt.flatten())

    hist = fit(model, loss_fn, next_batch, steps, lr=2e-3, clip=1.0,
               eval_fn=eval_fn, eval_every=200, amp=False, device=dev)
    model.load_state_dict(best["state"])
    return hist, best


saved = torch.load(ckpt("ch05/couplet_bi.pt"), map_location=dev, weights_only=False)
full = Seq2Seq(len(v)).to(dev)
full.load_state_dict(saved["model"])
full_loss, _ = evaluate(full, test_data, dev, v.bos)
full_acc, _ = accuracy(full, test_data, dev, v.bos)
shuf_loss, _ = evaluate(full, shuffled, dev, v.bos)
shuf_acc, _ = accuracy(full, shuffled, dev, v.bos)

seed_all(0)
no_src = DecoderOnly(len(v)).to(dev)
hist, best = train_no_source(no_src, [t for _, t in train_data], [t for _, t in val_data], STEPS)
no_loss, no_acc = eval_no_source(no_src, [t for _, t in test_data])

header = ["设置", "参数", "测试损失", "逐字准确率"]
rows = [["完整上句", fmt_count(count_params(full)), f"{full_loss:.3f}", pct(full_acc)],
        ["没有编码器", fmt_count(count_params(no_src)), f"{no_loss:.3f}", pct(no_acc)],
        ["打乱上句", fmt_count(count_params(full)), f"{shuf_loss:.3f}", pct(shuf_acc)]]
print(table(header, rows))
print(f"没有编码器：最好验证损失 {best['val']:.3f}，训练 {STEPS} 步用了 {hist['seconds']:.0f} 秒")
print("原诗下句 | 只有解码器写的")
for p in sample(test_pairs, 3, seed=13):
    tgt = torch.tensor([v.encode(p["tgt"])], device=dev)
    print(f"{p['tgt']} | {v.decode(no_src.free_generate(tgt, v.bos)[0])}")

rec = Rec(__file__)
rec.table("table", "三种设置的比较", header, rows, align=["l", "r", "r", "r"],
          note="本机一次运行，测试集 5324 对；打乱上句保持下句不变")
rec.save()
