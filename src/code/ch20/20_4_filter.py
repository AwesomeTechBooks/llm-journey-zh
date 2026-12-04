# needs: ch20/20_2_memorize
# timeout: 600
"""规则过滤：按 FineWeb 思路在全唐诗上串行跑四条启发式规则，用幸存语料重训并按验证子集对照。"""
import random

import torch
import torch.nn.functional as F

from common.fmt import pct, table
from common.gpt import GPTConfig, build, load
from common.paths import ckpt
from common.poems import lm_tokens, lm_tokens_from, load_poems, vocab
from common.rec import Rec
from common.train import device, seed_all, train_lm

BATCH = 64
CTX = 128

v, dev = vocab(), device()
train_poems = load_poems("train")
val_poems = load_poems("val")
val_tokens = lm_tokens("val")

# 加载 20.2 保存的正常语料基线 A（保持步数和评估间隔完全一致）
model_a, meta_a = load(ckpt("ch20/baseline_a.pt"), device=dev)
STEPS = meta_a["steps"]
EVAL_EVERY = meta_a["eval_every"]

# ---------------------------------------------------------------- 规则过滤
# ANCHOR: rules
RULES = [
    ("全诗短于 20 字",   lambda p: len(p["text"]) >= 20),
    ("句长不在 4–8 字",  lambda p: all(4 <= len(ln) <= 8 for ln in p["lines"])),
    ("含重复句",         lambda p: len(p["lines"]) == len(set(p["lines"]))),
    ("含表外生僻字",     lambda p: all(c in v.stoi for c in p["text"])),
]


def apply_rules(poems):
    """串行执行规则过滤，返回幸存列表、每步统计和被扔样本。"""
    cur, stats, dropped_samples = list(poems), [], {}
    stats.append(["原始训练集", 0, len(cur), "100.0%"])
    for name, keep in RULES:
        kept, dropped = [], []
        for p in cur:
            (kept if keep(p) else dropped).append(p)
        stats.append([name, len(dropped), len(kept), pct(len(kept) / len(poems))])
        dropped_samples[name] = dropped
        cur = kept
    return cur, stats, dropped_samples
# ANCHOR_END: rules


@torch.no_grad()
def eval_poems(model, poems_eval):
    """按首精确计算平均交叉熵（nat/字），同时返回 <unk> 位置上的平均交叉熵。"""
    model.eval()
    tot_loss = unk_loss = 0.0
    tot_tok = unk_tok = 0
    for p in poems_eval:
        ids = [v.eos] + v.encode(p["text"]) + [v.eos]
        for start in range(0, len(ids) - 1, CTX):
            chunk = ids[start:start + CTX + 1]
            bx = torch.tensor([chunk[:-1]], dtype=torch.long, device=dev)
            by = torch.tensor([chunk[1:]], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits, _, _ = model(bx)
            losses = F.cross_entropy(logits.float().view(-1, logits.size(-1)), by.view(-1), reduction="none")
            tot_loss += float(losses.sum())
            tot_tok += by.numel()
            is_unk = by.view(-1) == v.unk
            if is_unk.any():
                unk_loss += float(losses[is_unk].sum())
                unk_tok += int(is_unk.sum())
    return tot_loss / tot_tok, (unk_loss / unk_tok if unk_tok else 0.0), unk_tok


kept_train, filter_rows, dropped_samples = apply_rules(train_poems)
r_short, r_len, r_rep, r_unk = (fn for _, fn in RULES)
kept_val = [p for p in val_poems if all(fn(p) for _, fn in RULES)]
drop_val = [p for p in val_poems if not all(fn(p) for _, fn in RULES)]
drop_short = [p for p in drop_val if r_unk(p) and not r_short(p)]
drop_badlen = [p for p in drop_val if r_unk(p) and r_short(p) and not r_len(p)]
drop_unk = [p for p in drop_val if not r_unk(p)]

random.Random(0).shuffle(kept_train)
tr_tokens = lm_tokens_from(kept_train)

# 同一初始权重、同一训练配方在幸存语料上训练
cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384)
seed_all(0)
model_f = build(cfg).to(dev)
hist_f = train_lm(model_f, tr_tokens, val_tokens, steps=STEPS, batch_size=BATCH,
                  lr=1e-3, warmup=min(100, STEPS // 5), eval_every=EVAL_EVERY, seed=0, device=dev)

# 按验证集子集精确评测：把“含 <unk>”和“仅短诗/杂言”严格拆开
subsets = [
    ("全部验证集", val_poems),
    ("规则通过", kept_val),
    ("判掉：短于 20 字（不含 <unk>）", drop_short),
    ("判掉：句长不在 4–8 字（不含 <unk>）", drop_badlen),
    ("判掉：含表外生僻字 <unk>", drop_unk),
    ("规则判掉合计", drop_val),
]
cmp_rows = []
for label, sub in subsets:
    la, ua, un = eval_poems(model_a, sub)
    lf, uf, _ = eval_poems(model_f, sub)
    cmp_rows.append([label, len(sub), round(la, 3), round(lf, 3), f"{lf - la:+.3f}"])
    if label == "判掉：含表外生僻字 <unk>":
        unk_a, unk_f, unk_n = ua, uf, un

print(f"训练集过滤：{len(train_poems)} → {len(kept_train)} 首（{meta_a['train_tokens'] / 1e6:.2f}M → {len(tr_tokens) / 1e6:.2f}M token），"
      f"训练 {STEPS} 步耗时 {hist_f['seconds']:.0f}s")
print(table(["步骤 / 过滤规则", "扔掉诗数", "幸存诗数", "幸存比例"], filter_rows))

print("\n各规则扔掉的诗（每条节选 2 首）：")
for name, _ in RULES:
    ex = dropped_samples[name][:2]
    print(f"  [{name}]")
    for p in ex:
        print(f"    {p['author']}：{p['text'][:34]}")

print("\n最终验证损失分拆对比（逐首精确交叉熵，nat/字）：")
print(table(["验证子集", "诗数", "不过滤 (A)", "规则过滤后", "差值"], cmp_rows))
print(f"其中含 <unk> 子集里的 {unk_n} 个 <unk> 位置平均损失：不过滤 {unk_a:.3f} → 规则过滤后 {unk_f:.3f}（{unk_f - unk_a:+.3f}）")

rec = Rec(__file__)
rec.table("filters", "全唐诗训练集四步规则过滤幸存统计",
          ["步骤 / 过滤规则", "扔掉诗数", "幸存诗数", "幸存比例"],
          filter_rows, align=["l", "r", "r", "r"],
          note="原始语料在预处理阶段已剔除含缺字（□○●）与非汉字条目；此处在 51,874 首训练集上再串行过滤")
rec.table("val_cmp", "规则过滤前后在验证集各子集上的损失（nat/字）",
          ["验证子集", "诗数", "不过滤 (A)", "规则过滤后", "差值"],
          cmp_rows, align=["l", "r", "r", "r", "r"],
          note=f"两模型同初值、同配方各训 {STEPS} 步；逐首精确交叉熵，将含 <unk> 与纯短诗/杂言拆开")
rec.save()
