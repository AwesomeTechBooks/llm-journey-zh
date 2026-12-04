"""第 9 章的模型：原版编码器-解码器 Transformer（Vaswani et al. 2017）。

结构：
    编码器：N 层（多头自注意力 + 前馈网络），Post-LN
    解码器：N 层（因果多头自注意力 + 交叉注意力 + 前馈网络），Post-LN
    位置编码：固定正弦位置编码（复用 common.gpt.sinusoid）
    词嵌入与输出层共享权重，嵌入乘以 sqrt(d)
"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.gpt import sinusoid
from common.poems import load_poems, vocab
from common.train import batches, lr_at, seed_all


class MultiHeadAttn(nn.Module):
    """多头缩放点积注意力：q_in == kv_in 时为自注意力，kv_in 为编码器输出时为交叉注意力。"""

    def __init__(self, d, n_head, dropout=0.0):
        super().__init__()
        assert d % n_head == 0
        self.n_head = n_head
        self.hd = d // n_head
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.drop = dropout

    def forward(self, q_in, kv_in, causal=False, return_attn=False):  # q_in: [B, T, d], kv_in: [B, S, d]
        B, T, d = q_in.shape
        S = kv_in.shape[1]
        H, hd = self.n_head, self.hd
        q = self.q(q_in).view(B, T, H, hd).transpose(1, 2)            # [B, H, T, hd]
        k = self.k(kv_in).view(B, S, H, hd).transpose(1, 2)           # [B, H, S, hd]
        v = self.v(kv_in).view(B, S, H, hd).transpose(1, 2)           # [B, H, S, hd]
        if return_attn:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)           # [B, H, T, S]
            if causal:
                mask = torch.ones(T, S, dtype=torch.bool, device=q.device).tril()
                att = att.masked_fill(~mask, float("-inf"))
            att = att.softmax(-1)
            y = att @ v
        else:
            att = None
            y = F.scaled_dot_product_attention(q, k, v, is_causal=causal and T > 1,
                                               dropout_p=self.drop if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, T, d)
        return self.o(y), att


class FFN(nn.Module):
    def __init__(self, d, d_ff, dropout=0.0):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff)
        self.w2 = nn.Linear(d_ff, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.drop(F.relu(self.w1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d, n_head, d_ff, dropout=0.0):
        super().__init__()
        self.self_attn = MultiHeadAttn(d, n_head, dropout)
        self.ff = FFN(d, d_ff, dropout)
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                             # x: [B, S, d]
        a, _ = self.self_attn(x, x)
        x = self.n1(x + self.drop(a))                                 # Post-LN：先加残差再归一化
        x = self.n2(x + self.drop(self.ff(x)))
        return x


# ANCHOR: decoder_layer
class DecoderLayer(nn.Module):
    """解码器一层：因果自注意力 -> 交叉注意力 -> 前馈，每个子层外包残差与 Post-LN。"""

    def __init__(self, d, n_head, d_ff, dropout=0.0):
        super().__init__()
        self.self_attn = MultiHeadAttn(d, n_head, dropout)
        self.cross_attn = MultiHeadAttn(d, n_head, dropout)
        self.ff = FFN(d, d_ff, dropout)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, return_attn=False):                     # x: [B, T, d], mem: [B, S, d]
        a, _ = self.self_attn(x, x, causal=True)                      # 只看自己和左边已生成的字
        x = self.n1(x + self.drop(a))
        c, att = self.cross_attn(x, mem, return_attn=return_attn)     # Q 来自解码器，K/V 来自编码器
        x = self.n2(x + self.drop(c))
        x = self.n3(x + self.drop(self.ff(x)))
        return x, att
# ANCHOR_END: decoder_layer


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d=256, n_head=4, n_layer=4, d_ff=1024, max_len=256, dropout=0.0):
        super().__init__()
        self.d = d
        self.scale = math.sqrt(d)
        self.tok = nn.Embedding(vocab_size, d)
        self.register_buffer("pe", sinusoid(max_len, d), persistent=False)
        self.drop = nn.Dropout(dropout)
        self.enc = nn.ModuleList(EncoderLayer(d, n_head, d_ff, dropout) for _ in range(n_layer))
        self.dec = nn.ModuleList(DecoderLayer(d, n_head, d_ff, dropout) for _ in range(n_layer))
        self.head = nn.Linear(d, vocab_size, bias=True)
        self.head.weight = self.tok.weight                            # 嵌入与输出层共享权重
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, src):                                            # src: [B, S]
        S = src.shape[1]
        x = self.drop(self.tok(src) * self.scale + self.pe[:S].to(self.tok.weight.dtype))
        for layer in self.enc:
            x = layer(x)
        return x                                                      # [B, S, d]

    def decode(self, tgt_in, mem, return_attn=False):                 # tgt_in: [B, T], mem: [B, S, d]
        T = tgt_in.shape[1]
        x = self.drop(self.tok(tgt_in) * self.scale + self.pe[:T].to(mem.dtype))
        atts = []
        for layer in self.dec:
            x, att = layer(x, mem, return_attn=return_attn)
            if return_attn:
                atts.append(att)                                      # [B, H, T, S]
        return self.head(x), (atts if return_attn else None)

    def forward(self, src, tgt, bos, return_attn=False):
        """老师强制：解码器输入为 [<bos>, y_1, ..., y_{T-1}]，预测 [y_1, ..., y_T]。"""
        mem = self.encode(src)
        tgt_in = torch.cat([torch.full_like(tgt[:, :1], bos), tgt[:, :-1]], dim=1)
        return self.decode(tgt_in, mem, return_attn=return_attn)

    @torch.no_grad()
    def generate(self, src, bos, topk=8, return_attn=False):
        """贪心逐字生成 len(src) 个字；src: [1, S]。返回 (id 列表, 每步记录列表)。"""
        was = self.training
        self.eval()
        mem = self.encode(src)
        ys = torch.full((1, 1), bos, dtype=torch.long, device=src.device)
        out, steps = [], []
        for _ in range(src.shape[1]):
            logits, atts = self.decode(ys, mem, return_attn=return_attn)
            p = F.softmax(logits[0, -1].float(), dim=-1)
            top = p.topk(topk)
            nxt = int(logits[0, -1].argmax())
            out.append(nxt)
            attn = None
            if return_attn:
                # 4 层 × 多头平均，取当前生成位置对上句各位置的权重 [S]
                attn = torch.stack([a[0, :, -1, :] for a in atts]).mean(dim=(0, 1)).tolist()
            steps.append({"cands": list(zip(top.indices.tolist(), top.values.tolist())), "attn": attn})
            ys = torch.cat([ys, torch.tensor([[nxt]], device=src.device)], dim=1)
        self.train(was)
        return out, steps


# ---------------------------------------------------------------- 数据与训练

def encode_pairs(pairs, v):
    return [(v.encode(p["src"]), v.encode(p["tgt"])) for p in pairs]


def recite_pairs(split, lengths, per_length, seed=0):
    """与第 6 章完全一致的倒背数据生成。"""
    v = vocab()
    rng = random.Random(seed)
    texts = [p["text"] for p in load_poems(split)]
    out = []
    for L in lengths:
        pool = [t for t in texts if len(t) >= L]
        for _ in range(per_length):
            t = rng.choice(pool)
            i = rng.randrange(len(t) - L + 1)
            seg = t[i:i + L]
            out.append((v.encode(seg), v.encode(seg[::-1])))
    return out


def length_batches(data, batch_size, seed):
    """按上句长度分组后再切批，批内长度一致；各组的批次交错打乱。"""
    groups = {}
    for x in data:
        groups.setdefault(len(x[0]), []).append(x)
    all_batches = []
    for k, items in sorted(groups.items()):
        all_batches += list(batches(items, batch_size, shuffle=True, seed=seed + k))
    order = list(batches(list(range(len(all_batches))), 1, shuffle=True, seed=seed))
    return [all_batches[i[0]] for i in order]


def to_tensors(batch, dev):
    src = torch.tensor([b[0] for b in batch], device=dev)
    tgt = torch.tensor([b[1] for b in batch], device=dev)
    return src, tgt


@torch.no_grad()
def evaluate(model, data, dev, bos, batch_size=512, amp=True):
    """返回 (标准交叉熵 NLL, 总体逐字准确率, 按 (长度, 位置) 汇总的准确率字典)。"""
    was = model.training
    model.eval()
    total_loss, total_hit, total_n = 0.0, 0, 0
    by_pos = {}
    for batch in length_batches(data, batch_size, seed=0):
        src, tgt = to_tensors(batch, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev == "cuda"):
            logits, _ = model(src, tgt, bos)
        lg = logits.float()
        total_loss += F.cross_entropy(lg.flatten(0, 1), tgt.flatten(), reduction="sum").item()
        pred = lg.argmax(-1)
        correct = pred == tgt
        total_hit += int(correct.sum().item())
        total_n += tgt.numel()
        right = correct.float().sum(0).tolist()
        L = tgt.shape[1]
        for i, r in enumerate(right):
            h = by_pos.setdefault((L, i), [0.0, 0])
            h[0] += r
            h[1] += tgt.shape[0]
    model.train(was)
    return total_loss / total_n, total_hit / total_n, {k: h[0] / h[1] for k, h in sorted(by_pos.items())}


def train_seq2seq(model, train_data, val_data, steps, dev, bos, batch_size=256,
                  lr=1e-3, warmup=200, schedule="cosine", label_smoothing=0.0,
                  betas=(0.9, 0.98), eps=1e-9, clip=1.0, log_every=200, seed=0, amp=True):
    """训练编码器-解码器 Transformer。若遇到 NaN/inf 提前停止并标记 diverged=True。"""
    seed_all(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=betas, eps=eps)
    val_curve, train_curve = [], []
    step, epoch, tokens, diverged = 0, 0, 0, False
    run_loss, run_n = 0.0, 0
    model.train()
    while step < steps:
        for batch in length_batches(train_data, batch_size, seed=seed * 100 + epoch):
            if step % log_every == 0:
                vl, va, _ = evaluate(model, val_data, dev, bos, amp=amp)
                if math.isnan(vl) or math.isinf(vl):
                    diverged = True
                    break
                val_curve.append((step, vl, va))
                if run_n:
                    train_curve.append((step, run_loss / run_n))
                    run_loss, run_n = 0.0, 0
            cur_lr = lr_at(step, steps, lr, warmup=warmup, schedule=schedule) if warmup or schedule != "constant" else lr
            for g in opt.param_groups:
                g["lr"] = cur_lr
            src, tgt = to_tensors(batch, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev == "cuda"):
                logits, _ = model(src, tgt, bos)
                loss = F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten(),
                                       label_smoothing=label_smoothing)
            if not torch.isfinite(loss):
                diverged = True
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            run_loss += float(loss)
            run_n += 1
            tokens += src.numel() + tgt.numel()
            step += 1
            if step >= steps:
                break
        if diverged:
            break
        epoch += 1
    if not diverged:
        vl, va, _ = evaluate(model, val_data, dev, bos, amp=amp)
        if math.isnan(vl) or math.isinf(vl):
            diverged = True
        else:
            val_curve.append((step, vl, va))
            if run_n:
                train_curve.append((step, run_loss / run_n))
    return {"val": val_curve, "train": train_curve, "tokens": tokens, "steps": step, "diverged": diverged}
