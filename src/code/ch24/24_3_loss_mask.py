# needs: ch12/12_1_train
# timeout: 450
"""对照实验：同一份 2000 首 SFT 数据，全量 token 算损失 vs 只在“诗：”之后算损失（3 个种子）。"""
import copy

from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import sample, vocab
from common.rec import Rec
from common.train import device, seed_all
from sft import (PROMPT_FMT, eval_generation, eval_sft_loss, sft_poems, train_sft)

STEPS = 400
EVAL_EVERY = 50
SEEDS = (0, 1, 2)
N_TRAIN = 2000
N_EVAL = 100
LR = 3e-4

v, dev = vocab(), device()
train_all = sft_poems("train")
val_all = sft_poems("val")
train_sub = sample(train_all, N_TRAIN, seed=0)
eval_sub = sample(val_all, N_EVAL, seed=0)

# 统计提示 token 在整条序列里占的比例
p_toks = sum(len(v.encode(PROMPT_FMT.format(title=p["title"]))) - 1 for p in train_sub)
a_toks = sum(len(v.encode(p["text"])) + 1 for p in train_sub)
prompt_ratio = p_toks / (p_toks + a_toks)

base_model, _ = load(ckpt("poem_gpt/base.pt"), device=dev)
base_ans = eval_sft_loss(base_model, val_all, v, device=dev)
base_title = eval_sft_loss(base_model, val_all, v, device=dev, only_title=True)
base_gen = eval_generation(base_model, eval_sub, v, device=dev)

runs = {"全量损失": [], "回答掩码": []}
for seed in SEEDS:
    for name, mask in [("全量损失", False), ("回答掩码", True)]:
        seed_all(seed)
        m = copy.deepcopy(base_model).to(dev)
        hist = train_sft(m, train_sub, val_all, v, steps=STEPS, mask_prompt=mask,
                         batch_size=64, lr=LR, warmup=40, eval_every=EVAL_EVERY,
                         seed=seed, device=dev, early_stop=False)
        ans_loss = eval_sft_loss(m, val_all, v, device=dev)
        title_loss = eval_sft_loss(m, val_all, v, device=dev, only_title=True)
        gen = eval_generation(m, eval_sub, v, device=dev)
        runs[name].append({"seed": seed, "hist": hist, "ans": ans_loss, "best": hist["best"]["val"],
                           "best_step": hist["best"]["step"], "title": title_loss, "gen": gen})


def mean(xs):
    return sum(xs) / len(xs)


def fmt_range(xs, digits=3):
    return f"{mean(xs):.{digits}f} ({min(xs):.{digits}f}~{max(xs):.{digits}f})"


print(f"数据：去重后五绝/七绝 {N_TRAIN} 首训练（提示占 {pct(prompt_ratio)} token），"
      f"{len(val_all)} 首验证（生成抽 {N_EVAL} 首）")
print(f"配方：同一 base 初值，{len(SEEDS)} 个种子各训 {STEPS} 步，每 {EVAL_EVERY} 步评估验证集答案损失")
print(f"批大小 64，{STEPS} 步共抽 {STEPS * 64} 个样本，平均每首被抽中 {STEPS * 64 / N_TRAIN:.1f} 次\n")

rows = [
    ["Base（未微调）", f"{base_ans:.3f}", f"{base_ans:.3f}", f"{base_title:.3f}",
     pct(base_gen["valid_rate"]), pct(base_gen["eos_rate"]), pct(base_gen["shi_rate"])],
]
for name in ["全量损失", "回答掩码"]:
    rs = runs[name]
    rows.append([
        name,
        fmt_range([r["best"] for r in rs]),
        fmt_range([r["ans"] for r in rs]),
        f"{mean([r['title'] for r in rs]):.3f}",
        pct(mean([r["gen"]["valid_rate"] for r in rs])),
        pct(mean([r["gen"]["eos_rate"] for r in rs])),
        pct(mean([r["gen"]["shi_rate"] for r in rs])),
    ])
print(table(["方法", "最低答案损失（均值/范围）", "终步答案损失", "终步题目损失",
             "格式合规", "命中eos", "给题首字诗"],
            rows, align=["l", "r", "r", "r", "r", "r", "r"]))
ans_diff = mean([r["ans"] for r in runs["回答掩码"]]) - mean([r["ans"] for r in runs["全量损失"]])
print(f"终步答案损失差（掩码 - 全量）：{ans_diff:.3f} nat")

print("\n逐种子明细（最低答案损失 / 对应步数 / 终步答案损失 / 格式合规）：")
for name in ["全量损失", "回答掩码"]:
    sec = sum(r["hist"]["seconds"] for r in runs[name])
    parts = [f"s{r['seed']}: {r['best']:.3f}@{r['best_step']} -> {r['ans']:.3f}, 合规 {pct(r['gen']['valid_rate'])}"
             for r in runs[name]]
    print(f"  {name}（3 种子共 {sec:.1f} 秒）：" + "；".join(parts))

for name in ["全量损失", "回答掩码"]:
    print(f"\n[{name}，seed=0] 生成样本（前 2 首）：")
    for title, text, ok, eos in runs[name][0]["gen"]["samples"][:2]:
        tag = "合规" if ok else ("未停" if not eos else "不合规")
        print(f"  题：{title}；诗：{text[:36]}  [{tag}]")

# 录制：3 种子平均验证答案损失曲线 + 格式柱状图
xs = [s for s, _ in runs["全量损失"][0]["hist"]["val"]]
curve_series = []
for name in ["全量损失", "回答掩码"]:
    ys = [mean([r["hist"]["val"][i][1] for r in runs[name]]) for i in range(len(xs))]
    curve_series.append({"name": name, "x": xs, "y": ys})

rec = Rec(__file__)
rec.curve("loss", "全量损失与回答掩码的验证集答案损失",
          curve_series,
          x={"label": "训练步数"}, y={"label": "答案 token 交叉熵（nat/字）"},
          note="本机 3 个种子平均，同一 base 初值与批序，2000 首子集各训 400 步")
rec.bar("format", "两种损失掩码的格式合规率与触发比例",
        ["命中 <eos>", "格式合规率", "只给“题：标题；”首字是“诗”"],
        [{"name": "Base", "values": [base_gen["eos_rate"], base_gen["valid_rate"], base_gen["shi_rate"]]},
         {"name": "全量损失", "values": [mean([r["gen"]["eos_rate"] for r in runs["全量损失"]]),
                                         mean([r["gen"]["valid_rate"] for r in runs["全量损失"]]),
                                         mean([r["gen"]["shi_rate"] for r in runs["全量损失"]])]},
         {"name": "回答掩码", "values": [mean([r["gen"]["eos_rate"] for r in runs["回答掩码"]]),
                                         mean([r["gen"]["valid_rate"] for r in runs["回答掩码"]]),
                                         mean([r["gen"]["shi_rate"] for r in runs["回答掩码"]])]}],
        y={"label": "比例", "percent": True, "min": 0, "max": 1},
        note=f"验证集抽 {N_EVAL} 首，3 个种子平均，贪心生成最多 48 字")
rec.save()
