"""唐诗题材 3 分类（送别/边塞/山水）：从零训练 6 层分类器 vs 微调 bert-base-chinese。"""
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging as hf_logging

from common.fmt import pct, table
from common.paths import model_path
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import batches, count_params, device, fmt_count, lr_at, pad_batch, seed_all

hf_logging.set_verbosity_error()

EPOCHS = 3
BATCH_SIZE = 32
MAX_LEN = 128
PER_CLASS = 800
LABELS = ["送别", "边塞", "山水"]

# ANCHOR: topic_rules
TOPIC_RULES = {
    "送别": ["送", "别", "饯", "赠行", "离筵"],
    "边塞": [
        "塞", "从军", "战", "征人", "征夫", "征戍", "征战", "远征",
        "边城", "边庭", "边愁", "边思", "边将", "边秋", "三边", "戍", "烽",
        "羌", "陇", "凉州", "玉门", "单于", "碛", "胡笳", "胡骑", "胡尘",
        "胡沙", "胡兵", "将军", "军行", "行军", "连营", "军营", "戎",
        "雁门", "交河", "天山", "轮台", "榆关", "辽东", "辽西", "幽州", "蓟北", "沙场",
    ],
    "山水": ["山", "水", "江", "湖", "溪", "泉", "峰", "岭", "瀑", "潭", "岩", "谷", "涧", "岳", "松"],
}
# ANCHOR_END: topic_rules


def build_dataset():
    """按题目关键词构造弱标签 3 分类数据集；按正文去重防止切分泄漏，输入只用正文、不含题目。"""
    by_cls = {k: [] for k in LABELS}
    seen = set()
    multi = 0
    for p in load_poems():
        title = p["title"]
        if "乐章" in title:
            continue
        text = p["text"]
        if text in seen:
            continue
        seen.add(text)
        hits = [k for k in LABELS if any(w in title for w in TOPIC_RULES[k])]
        if len(hits) == 1:
            by_cls[hits[0]].append((text, LABELS.index(hits[0])))
        elif len(hits) > 1:
            multi += 1
    rng = random.Random(0)
    train_s, val_s, test_s = [], [], []
    for k in LABELS:
        items = list(by_cls[k])
        rng.shuffle(items)
        items = items[:PER_CLASS]
        n_tr, n_va = int(PER_CLASS * 0.8), int(PER_CLASS * 0.1)
        train_s += items[:n_tr]
        val_s += items[n_tr:n_tr + n_va]
        test_s += items[n_tr + n_va:]
    assert not ({t for t, _ in train_s} & {t for t, _ in val_s})
    assert not ({t for t, _ in train_s} & {t for t, _ in test_s})
    assert not ({t for t, _ in val_s} & {t for t, _ in test_s})
    return train_s, val_s, test_s, {k: len(by_cls[k]) for k in LABELS}, multi


class ScratchClassifier(nn.Module):
    """从零初始化的 6 层双向 Transformer 编码器（带自注意力 padding mask）+ 均值池化分类头。"""

    def __init__(self, vocab_size, pad_id, num_labels=3):
        super().__init__()
        d = 384
        self.pad_id = pad_id
        self.tok = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.pos = nn.Embedding(MAX_LEN, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.tok.weight[pad_id].zero_()
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=6, dim_feedforward=4 * d,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(
            layer, num_layers=6, norm=nn.LayerNorm(d), enable_nested_tensor=False,
        )
        self.drop = nn.Dropout(0.1)
        self.cls = nn.Linear(d, num_labels)

    def forward(self, ids):
        B, T = ids.shape
        x = self.drop(self.tok(ids) + self.pos(torch.arange(T, device=ids.device)))
        pad_mask = ids == self.pad_id                      # [B, T]，True 表示需要遮蔽的 <pad>
        h = self.enc(x, src_key_padding_mask=pad_mask)     # [B, T, d]
        valid = (~pad_mask).unsqueeze(-1).to(h.dtype)
        pooled = (h * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        return self.cls(pooled)


def metrics(preds, golds, texts):
    """计算总准确率、每类准确率、3x3 混淆矩阵，以及正文含/不含题目词的子集准确率。"""
    n = len(golds)
    cm = [[0] * 3 for _ in range(3)]
    for p, g in zip(preds, golds):
        cm[g][p] += 1
    acc = sum(cm[i][i] for i in range(3)) / n
    per_cls = [cm[i][i] / max(1, sum(cm[i])) for i in range(3)]
    kw_hit = kw_n = nokw_hit = nokw_n = 0
    for p, g, t in zip(preds, golds, texts):
        has_kw = any(w in t for w in TOPIC_RULES[LABELS[g]])
        if has_kw:
            kw_hit += int(p == g)
            kw_n += 1
        else:
            nokw_hit += int(p == g)
            nokw_n += 1
    return {
        "acc": acc, "per_cls": per_cls, "cm": cm,
        "kw_acc": kw_hit / max(1, kw_n), "kw_n": kw_n,
        "nokw_acc": nokw_hit / max(1, nokw_n), "nokw_n": nokw_n,
    }


def run_scratch(train_s, val_s, test_s, dev):
    seed_all(0)
    v = vocab()
    model = ScratchClassifier(len(v), v.pad).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    steps_per_ep = math.ceil(len(train_s) / BATCH_SIZE)
    total_steps = steps_per_ep * EPOCHS

    @torch.no_grad()
    def predict(data):
        model.eval()
        preds, golds = [], []
        for batch in batches(data, BATCH_SIZE, shuffle=False):
            seqs = [v.encode(t)[:MAX_LEN] for t, _ in batch]
            x = pad_batch(seqs, v.pad, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(x)
            preds += lg.argmax(-1).tolist()
            golds += [y for _, y in batch]
        return preds, golds

    best_val, best_ep, best_state = -1.0, 0, None
    t0 = time.perf_counter()
    step = 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        for batch in batches(train_s, BATCH_SIZE, shuffle=True, seed=ep):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, 5e-4, warmup=max(1, total_steps // 10), schedule="cosine", min_ratio=0.05)
            seqs = [v.encode(t)[:MAX_LEN] for t, _ in batch]
            x = pad_batch(seqs, v.pad, dev)
            y = torch.tensor([lbl for _, lbl in batch], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        vp, vg = predict(val_s)
        va = sum(int(a == b) for a, b in zip(vp, vg)) / len(vg)
        if va > best_val:
            best_val, best_ep = va, ep
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    if dev == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    model.load_state_dict(best_state)
    tp, tg = predict(test_s)
    res = metrics(tp, tg, [t for t, _ in test_s])
    res.update({"params": count_params(model), "best_ep": best_ep, "best_val": best_val, "seconds": secs})
    return res


def run_bert(train_s, val_s, test_s, dev):
    seed_all(0)
    path = model_path("bert-base-chinese")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=3, use_kernels=False).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps_per_ep = math.ceil(len(train_s) / BATCH_SIZE)
    total_steps = steps_per_ep * EPOCHS

    @torch.no_grad()
    def predict(data):
        model.eval()
        preds, golds = [], []
        for batch in batches(data, BATCH_SIZE, shuffle=False):
            enc = tok([t for t, _ in batch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(**enc).logits
            preds += lg.argmax(-1).tolist()
            golds += [y for _, y in batch]
        return preds, golds

    best_val, best_ep, best_state = -1.0, 0, None
    t0 = time.perf_counter()
    step = 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        for batch in batches(train_s, BATCH_SIZE, shuffle=True, seed=ep):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, 2e-5, warmup=max(1, total_steps // 10), schedule="cosine", min_ratio=0.05)
            enc = tok([t for t, _ in batch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
            y = torch.tensor([lbl for _, lbl in batch], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = model(**enc, labels=y).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        vp, vg = predict(val_s)
        va = sum(int(a == b) for a, b in zip(vp, vg)) / len(vg)
        if va > best_val:
            best_val, best_ep = va, ep
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    if dev == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    model.load_state_dict(best_state)
    tp, tg = predict(test_s)
    res = metrics(tp, tg, [t for t, _ in test_s])
    res.update({"params": count_params(model), "best_ep": best_ep, "best_val": best_val, "seconds": secs})
    return res


dev = device()
train_s, val_s, test_s, raw_cnt, multi = build_dataset()
print(f"弱标签单类候选：送别 {raw_cnt['送别']}、边塞 {raw_cnt['边塞']}、山水 {raw_cnt['山水']}（跳过多类重叠 {multi} 首）")
print(f"均衡抽样每类 {PER_CLASS} 首：训练 {len(train_s)}、验证 {len(val_s)}、测试 {len(test_s)}；各训练 {EPOCHS} 个 epoch")

res_scratch = run_scratch(train_s, val_s, test_s, dev)
res_bert = run_bert(train_s, val_s, test_s, dev)

summary_rows = [
    ["从零 6 层", fmt_count(res_scratch["params"]), res_scratch["best_ep"], pct(res_scratch["best_val"]),
     pct(res_scratch["acc"]), pct(res_scratch["kw_acc"]), pct(res_scratch["nokw_acc"]), round(res_scratch["seconds"], 1)],
    ["微调 BERT", fmt_count(res_bert["params"]), res_bert["best_ep"], pct(res_bert["best_val"]),
     pct(res_bert["acc"]), pct(res_bert["kw_acc"]), pct(res_bert["nokw_acc"]), round(res_bert["seconds"], 1)],
]
print("\n测试集结果（正文含题目词 %d 首，不含 %d 首）：" % (res_bert["kw_n"], res_bert["nokw_n"]))
print(table(
    ["模型", "参数", "最佳epoch", "验证准确率", "测试准确率", "含词子集", "无词子集", "耗时(s)"],
    summary_rows,
))

for title, res in [("从零 6 层", res_scratch), ("微调 BERT", res_bert)]:
    print(f"\n{title} 混淆矩阵（行=真实，列=预测）：")
    cm_rows = [[LABELS[i]] + res["cm"][i] for i in range(3)]
    print(table(["真实\\预测"] + LABELS, cm_rows))

per_test = PER_CLASS // 10
rec = Rec(__file__)
rec.bar(
    "bar",
    "题材 3 分类测试准确率：从零训练 vs 微调 BERT",
    categories=["总计"] + LABELS,
    series=[
        {"name": "从零 6 层", "values": [res_scratch["acc"]] + res_scratch["per_cls"]},
        {"name": "微调 BERT", "values": [res_bert["acc"]] + res_bert["per_cls"]},
    ],
    y={"label": "准确率", "unit": "%", "percent": True, "min": 0},
    note=f"训练 {len(train_s)} 首、测试 {len(test_s)} 首（每类 {per_test} 首），各训 {EPOCHS} 个 epoch 取最佳验证集",
)
rec.heat(
    "confusion",
    f"题材 3 分类混淆矩阵（测试集每类 {per_test} 首）",
    samples=[
        {"name": "微调 BERT", "rows": LABELS, "cols": LABELS, "values": res_bert["cm"]},
        {"name": "从零 6 层", "rows": LABELS, "cols": LABELS, "values": res_scratch["cm"]},
    ],
    row_label="真实题材（弱标签）",
    col_label="模型预测",
    range=[0, per_test],
    samples_label="模型",
    note=f"颜色深浅表示测试集诗的首数（悬停格子或展开文字版查看具体数值），每行合计 {per_test} 首；输入只有正文、不含题目",
)
rec.table(
    "subset",
    "含词子集与无词子集的测试准确率对照",
    columns=["模型", "总准确率", f"含词子集（{res_bert['kw_n']} 首）", f"无词子集（{res_bert['nokw_n']} 首）"],
    rows=[
        ["从零 6 层", pct(res_scratch["acc"]), pct(res_scratch["kw_acc"]), pct(res_scratch["nokw_acc"])],
        ["微调 BERT", pct(res_bert["acc"]), pct(res_bert["kw_acc"]), pct(res_bert["nokw_acc"])],
    ],
    align=["l", "r", "r", "r"],
    note="按测试诗正文是否出现本类题目关键词拆分，输入不含诗题",
)
rec.save()
