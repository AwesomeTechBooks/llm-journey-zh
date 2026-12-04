# needs: ch15/15_2_switches
"""词嵌入共享（tie=True）与不共享（tie=False）对比：参数增量、按 token 频率分桶的验证损失和低频字续写。"""
import collections
import torch
import torch.nn.functional as F

from common.fmt import pct, table
from common.gpt import GPTConfig, build, load
from common.paths import ckpt
from common.poems import lm_tokens, sample, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all, train_lm

STEPS = 600
EVAL_EVERY = 100
BATCH_SIZE = 64
LR = 1e-3
WARMUP = 100
CTX = 128

BUCKETS = [
    ("极低频 (3–30)", 3, 30),
    ("低频 (31–300)", 31, 300),
    ("中频 (301–3000)", 301, 3000),
    ("高频 (>3000)", 3001, 10**9),
]

v, dev = vocab(), device()
train_tokens = lm_tokens("train")
val_tokens = lm_tokens("val")

# 1. 加载 15.2 保存的 base (tied)
tied, base_meta = load(ckpt("ch15/base.pt"), device=dev)
tied.eval()

# 2. 构造 untied：共享参数从与 base 同种子的初始模型拷贝，仅 head.weight 独立随机初始化
seed_all(0)
ref_init = build(GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384, tie=True))
seed_all(1)
untied = build(GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384, tie=False))
init_shared = {k: val for k, val in ref_init.state_dict().items() if k != "head.weight"}
untied.load_state_dict(init_shared, strict=False)
del ref_init
untied = untied.to(dev)

hist_u = train_lm(untied, train_tokens, val_tokens, steps=STEPS, batch_size=BATCH_SIZE,
                  lr=LR, warmup=WARMUP, eval_every=EVAL_EVERY, seed=0, device=dev)
untied.eval()

# ANCHOR: freq_eval
@torch.no_grad()
def loss_by_frequency(model, tokens, counts):
    """在验证集的完整不重叠窗口上逐 token 算交叉熵，再按训练集 token 频率分桶汇总。"""
    n_win = (len(tokens) - 1) // CTX
    sum_loss = [0.0] * len(BUCKETS)
    cnt_tok = [0] * len(BUCKETS)
    total_loss, total_n = 0.0, 0
    for i in range(0, n_win, BATCH_SIZE):
        j = min(i + BATCH_SIZE, n_win)
        x = torch.stack([tokens[k * CTX:(k + 1) * CTX] for k in range(i, j)]).to(dev)
        y = torch.stack([tokens[k * CTX + 1:(k + 1) * CTX + 1] for k in range(i, j)]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits, _, _ = model(x)
        losses = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none").cpu()
        ys = y.flatten().cpu().tolist()
        for tid, lval in zip(ys, losses.tolist()):
            total_loss += lval
            total_n += 1
            if tid < 4:
                continue
            c = counts[tid]
            for b, (_, lo, hi) in enumerate(BUCKETS):
                if lo <= c <= hi:
                    sum_loss[b] += lval
                    cnt_tok[b] += 1
                    break
    return total_loss / total_n, [sum_loss[b] / cnt_tok[b] for b in range(len(BUCKETS))], cnt_tok
# ANCHOR_END: freq_eval


counts = collections.Counter(train_tokens.tolist())
n_win = (len(val_tokens) - 1) // CTX
print(f"验证集 {len(val_tokens):,} 个 token；评估 {n_win * CTX:,} 个"
      f"（{n_win} 个完整窗口，尾部 {len(val_tokens) - n_win * CTX} 个未计）")
tied_all, tied_bins, bin_n = loss_by_frequency(tied, val_tokens, counts)
untied_all, untied_bins, _ = loss_by_frequency(untied, val_tokens, counts)

n_tied, n_untied = count_params(tied), count_params(untied)
diff = n_untied - n_tied
print(f"tied 参数：{n_tied:,}，untied 参数：{n_untied:,}，增加 {diff:,}（+{pct(diff / n_tied)}）")

summary_rows = [
    ["共享 (tie=True)", fmt_count(n_tied), "0", round(tied_all, 3), round(tied_bins[0], 3), round(tied_bins[-1], 3)],
    ["不共享 (tie=False)", fmt_count(n_untied), f"+{pct(diff / n_tied)}", round(untied_all, 3), round(untied_bins[0], 3), round(untied_bins[-1], 3)],
]
print(table(["配置", "参数量", "参数增量", "窗口验证损失", "极低频桶", "高频桶"],
            summary_rows, align=["l", "r", "r", "r", "r", "r"]))

bucket_rows = []
for (name, _, _), n, lt, lu in zip(BUCKETS, bin_n, tied_bins, untied_bins):
    bucket_rows.append([name, n, round(lt, 3), round(lu, 3), f"{lu - lt:+.3f}"])
print(f"\n按目标 token 的训练频率分桶（{n_win} 个完整窗口）：")
print(table(["频率桶（训练次数）", "验证 token", "共享损失", "不共享损失", "差值(不共享-共享)"],
            bucket_rows, align=["l", "r", "r", "r", "r"]))

# 抽 10 个低频字（训练集出现 5–20 次）作首字，比较两者贪心续写
low_chars = [v.itos[i] for i in range(4, len(v)) if 5 <= counts[i] <= 20]
picks = sample(low_chars, 10, seed=7)
print("\n10 个低频字（训练集出现 5–20 次）贪心续写 10 字（共享 / 不共享）：")
for ch in picks:
    ids = torch.tensor([[v.stoi[ch]]], device=dev)
    t_out = v.decode(tied.generate(ids, 10, greedy=True, stop=v.eos)[0]).replace("\n", "⏎")
    u_out = v.decode(untied.generate(ids, 10, greedy=True, stop=v.eos)[0]).replace("\n", "⏎")
    print(f"  {ch} (频次 {counts[v.stoi[ch]]:2d}) | {ch}{t_out}  /  {ch}{u_out}")

rec = Rec(__file__)
rec.table("loss_by_freq", "按目标 token 频率分桶的验证损失",
          ["频率桶（训练次数）", "验证 token", "共享损失", "不共享损失", "差值（不共享−共享）"],
          bucket_rows, align=["l", "r", "r", "r", "r"],
          note=f"{n_win} 个完整不重叠窗口，共 {n_win * CTX:,} 个 token（验证集 "
               f"{len(val_tokens):,} 个，尾部不足一个窗口未计）；均训练 {STEPS} 步")
rec.table("summary", "词嵌入共享与不共享对比",
          ["配置", "参数量", "参数增量", "窗口验证损失", "极低频桶", "高频桶"],
          summary_rows, align=["l", "r", "r", "r", "r", "r"],
          note="两组除输出层外使用完全相同的初始权重与训练批次")
rec.save()
