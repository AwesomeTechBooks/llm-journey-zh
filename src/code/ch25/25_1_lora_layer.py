# needs: ch12/12_1_train
"""从零实现 LoRA 层：在诗 GPT 上做秩消融、同预算全量微调对照与合并验证。"""
import copy
import random

import torch

from common.fmt import pct, table
from common.gpt import load as load_gpt
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import Timer, device, fmt_count, lr_at, seed_all
from lora import count_trainable, five_char_couplets, inject_lora, merge_lora

STEPS = 300
EVAL_EVERY = 50
BATCH = 64
LR = 5e-4
WARMUP = 30
WEIGHT_DECAY = 0.01
ALPHA = 16.0
RANKS = [1, 4, 16]

dev = device()
v = vocab()
train_pairs, eval_pairs = five_char_couplets(n_train=8000, n_eval=500, seed_train=0, seed_eval=42)


def encode_couplet(src, tgt):
    """编码成“上句：xxxxx，下句：yyyyy<eos>”，只在下句和 <eos> 上算损失。"""
    p_ids = v.encode(f"上句：{src}，下句：")
    t_ids = v.encode(tgt) + [v.eos]
    seq = p_ids + t_ids
    x = seq[:-1]
    y = [-100] * (len(p_ids) - 1) + t_ids
    return x, y


train_enc = [encode_couplet(it["src"], it["tgt"]) for it in train_pairs]
eval_enc = [encode_couplet(it["src"], it["tgt"]) for it in eval_pairs]


def make_batch(data, rng, batch_size):
    picks = [data[rng.randrange(len(data))] for _ in range(batch_size)]
    x = torch.tensor([p[0] for p in picks], dtype=torch.long, device=dev)
    y = torch.tensor([p[1] for p in picks], dtype=torch.long, device=dev)
    return x, y


@torch.no_grad()
def eval_loss(model):
    was = model.training
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(eval_enc), BATCH):
        chunk = eval_enc[i:i + BATCH]
        x = torch.tensor([p[0] for p in chunk], dtype=torch.long, device=dev)
        y = torch.tensor([p[1] for p in chunk], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            _, loss, _ = model(x, y)
        total += float(loss) * len(chunk)
        n += len(chunk)
    model.train(was)
    return total / n


def run_train(mode):
    """mode 为整数 r（LoRA）或 'full'（全量微调），同初值、同数据流、同配方训练。"""
    seed_all(0)
    model, _ = load_gpt(ckpt("poem_gpt/base.pt"), device=dev)
    if mode != "full":
        inject_lora(model, r=mode, alpha=ALPHA)
    train_n, total_n = count_trainable(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY,
                            fused=dev == "cuda")
    rng = random.Random(0)
    curve = []
    model.train()
    with Timer() as t:
        for step in range(STEPS + 1):
            if step % EVAL_EVERY == 0 or step == STEPS:
                curve.append((step, eval_loss(model)))
            if step == STEPS:
                break
            cur_lr = lr_at(step, STEPS, LR, warmup=WARMUP, schedule="cosine", min_ratio=0.1)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            x, y = make_batch(train_enc, rng, BATCH)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                _, loss, _ = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    return model, train_n, total_n, curve, t.seconds


@torch.no_grad()
def bench_forward(model, x, warmup=20, reps=100):
    for _ in range(warmup):
        model(x)
    with Timer() as t:
        for _ in range(reps):
            model(x)
    return t.seconds / reps * 1000.0


@torch.no_grad()
def check_merge(trained_model, dtype, label):
    """在指定精度下对比合并前后的 logits 最大差、贪心生成一致率和单步耗时。"""
    m = copy.deepcopy(trained_model).to(device=dev, dtype=dtype).eval()
    x_eval = torch.tensor([p[0] for p in eval_enc[:64]], dtype=torch.long, device=dev)
    prompts = [torch.tensor([v.encode(f"上句：{it['src']}，下句：")], dtype=torch.long, device=dev)
               for it in eval_pairs[:32]]

    logits_before, _, _ = m(x_eval)
    ms_before = bench_forward(m, x_eval)
    gens_before = [v.decode(m.generate(p, steps=6, greedy=True, stop=v.eos)[0]) for p in prompts]

    merge_lora(m)
    logits_after, _, _ = m(x_eval)
    ms_after = bench_forward(m, x_eval)
    gens_after = [v.decode(m.generate(p, steps=6, greedy=True, stop=v.eos)[0]) for p in prompts]

    max_diff = float((logits_before.float() - logits_after.float()).abs().max())
    same = sum(a == b for a, b in zip(gens_before, gens_after))
    return [label, f"{max_diff:.2e}", f"{same}/{len(prompts)}", f"{ms_before:.2f} ms", f"{ms_after:.2f} ms"]


# 校验第 0 步 B=0 时 LoRA 输出与底座完全一致，并预热一次 CUDA 算子
base_m, _ = load_gpt(ckpt("poem_gpt/base.pt"), device=dev)
base_m.eval()
x0 = torch.tensor([p[0] for p in eval_enc[:16]], dtype=torch.long, device=dev)
y0 = torch.tensor([p[1] for p in eval_enc[:16]], dtype=torch.long, device=dev)
with torch.no_grad():
    lg_base = base_m(x0)[0]
    inject_lora(base_m, r=16, alpha=ALPHA)
    lg_zero = base_m(x0)[0]
init_diff = float((lg_base - lg_zero).abs().max())
# 预热一次反向，避免第一组计时混入 CUDA 编译开销
base_m.train()
with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
    _, wloss, _ = base_m(x0, y0)
wloss.backward()
del base_m, wloss
if dev == "cuda":
    torch.cuda.synchronize()

curves, summary_rows = {}, []
model_r16 = None
for mode, name in [(1, "LoRA r=1"), (4, "LoRA r=4"), (16, "LoRA r=16"), ("full", "全量微调")]:
    m, tn, tot, curve, secs = run_train(mode)
    curves[name] = curve
    val0, val_end = curve[0][1], curve[-1][1]
    val_best = min(y for _, y in curve)
    summary_rows.append([name, fmt_count(tn), pct(tn / tot, 2),
                         round(val0, 3), round(val_best, 3), round(val_end, 3), f"{secs:.1f}s"])
    if mode == 16:
        model_r16 = m
    else:
        del m

print(f"第 0 步（B=0）与底座最大 logits 差：{init_diff:.2e}")
print(table(["配置", "可训练参数", "占比", "初始损失", "最优验证损失", "末步验证损失", "耗时"], summary_rows))

merge_rows = [
    check_merge(model_r16, torch.bfloat16, "bf16（r=16）"),
    check_merge(model_r16, torch.float32, "fp32（r=16）"),
]
print("\n合并验证（同一批 64 条输入、32 条贪心生成）：")
merge_header = ["精度", "logits 最大差", "贪心一致", "合并前耗时", "合并后耗时"]
print(table(merge_header, merge_rows, align=["l", "r", "r", "r", "r"]))

rec = Rec(__file__)
rec.curve(
    "rank_curve",
    "诗 GPT 对句适配：不同秩与全量微调的验证损失",
    [{"name": name, "x": [s for s, _ in c], "y": [y for _, y in c]} for name, c in curves.items()],
    x={"label": "训练步数"},
    y={"label": "下句交叉熵（nat）"},
    note=f"底座为第 12 章 13.0M 诗 GPT，8000 对训练、500 对验证，均训 {STEPS} 步（本机一次运行）",
)
rec.curve(
    "rank_zoom",
    "后 250 步的 LoRA 验证损失（局部放大）",
    [{"name": name, "x": [s for s, _ in c if s >= 50], "y": [y for s, y in c if s >= 50]}
     for name, c in curves.items() if name != "全量微调"],
    x={"label": "训练步数"},
    y={"label": "下句交叉熵（nat）", "min": 4.15, "max": 4.35},
    note="只画三条 LoRA；全量组同期从 4.35 升到 4.68，不在纵轴范围（本机一次运行）",
)
rec.table(
    "merge",
    "LoRA 合并前后的数值差、生成一致率与单步耗时",
    merge_header,
    merge_rows,
    align=["l", "r", "r", "r", "r"],
    note="诗 GPT r=16 适配器；同一批 64 条输入测 100 次前向均值，32 条贪心生成比对（本机一次运行）",
)
rec.save()
