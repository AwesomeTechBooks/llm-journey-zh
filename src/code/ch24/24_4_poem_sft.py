# needs: ch12/12_1_train
# timeout: 450
"""用 8000 首五绝/七绝做回答掩码 SFT，保存 ckpt/poem_gpt/sft.pt，并测格式与题目条件性。"""
from common.fmt import pct, table
from common.gpt import load, save
from common.paths import ckpt
from common.poems import sample, vocab
from common.rec import Rec
from common.train import device, seed_all
from sft import (PROMPT_FMT, control_titles, eval_generation, eval_sft_loss,
                 generate_poem, is_valid_jueju, paired_title_win_rate, sft_poems,
                 train_sft)

STEPS = 1000
EVAL_EVERY = 50
PATIENCE = 5
N_TRAIN = 8000
N_TEST = 100
LR = 3e-4

seed_all(0)
v, dev = vocab(), device()
train_all = sft_poems("train")
val_all = sft_poems("val")
test_all = sft_poems("test")
train_sub = sample(train_all, N_TRAIN, seed=0)
test_sub = sample(test_all, N_TEST, seed=0)
# 同长度、同重字次数的对照标题：排除标题长度和字面复现这两个混淆
test_pairs = [(p, q) for p, q in zip(test_sub, control_titles(test_sub)) if q is not None]
test_ok = [p for p, _ in test_pairs]
test_shuf = [q for _, q in test_pairs]
n_pair = len(test_pairs)
same_len = all(len(p["title"]) == len(q["title"]) for p, q in test_pairs)
diff_title = all(p["title"] != q["title"] for p, q in test_pairs)
same_overlap = all(sum(1 for c in p["title"] if c in p["text"]) ==
                   sum(1 for c in q["title"] if c in p["text"]) for p, q in test_pairs)
ov_ok = sum(sum(1 for c in p["title"] if c in p["text"]) for p in test_ok) / n_pair
ov_sh = sum(sum(1 for c in q["title"] if c in p["text"]) for p, q in test_pairs) / n_pair

base_model, _ = load(ckpt("poem_gpt/base.pt"), device=dev)
base_ok_loss = eval_sft_loss(base_model, test_ok, v, device=dev)
base_shuf_loss = eval_sft_loss(base_model, test_shuf, v, device=dev)
base_win = paired_title_win_rate(base_model, test_ok, test_shuf, v, device=dev)
base_gen = eval_generation(base_model, test_sub, v, device=dev)

sft_model, _ = load(ckpt("poem_gpt/base.pt"), device=dev)
hist = train_sft(sft_model, train_sub, val_all, v, steps=STEPS, mask_prompt=True,
                 batch_size=64, lr=LR, warmup=50, eval_every=EVAL_EVERY,
                 seed=0, device=dev, early_stop=True, patience=PATIENCE)

best_step, best_val = hist["best"]["step"], hist["best"]["val"]
sft_ok_loss = eval_sft_loss(sft_model, test_ok, v, device=dev)
sft_shuf_loss = eval_sft_loss(sft_model, test_shuf, v, device=dev)
sft_win = paired_title_win_rate(sft_model, test_ok, test_shuf, v, device=dev)
sft_gen = eval_generation(sft_model, test_sub, v, device=dev)

save(sft_model, ckpt("poem_gpt/sft.pt"), step=best_step, val=best_val,
     seconds=hist["seconds"], fmt="题：{title}；诗：{text}", prompt_fmt=PROMPT_FMT)

print(f"数据：去重后五绝/七绝 {N_TRAIN} 首训练，{len(val_all)} 首验证，{N_TEST} 首留出测试")
print(f"训练结束：最好验证答案损失 {best_val:.3f}，在第 {best_step} 步，"
      f"用了 {hist['seconds']:.1f} 秒（早停：连续 {PATIENCE} 次未降）")
print(f"题目对照：{N_TEST} 首里 {n_pair} 首有同长度标题可替换；长度全相同="
      f"{'是' if same_len else '否'}，标题均不同={'是' if diff_title else '否'}，"
      f"重字次数逐对相同={'是' if same_overlap else '否'}；"
      f"平均重字次数 正确 {ov_ok:.2f} / 对照 {ov_sh:.2f}\n")

rows = [
    ["Base", base_ok_loss, base_shuf_loss, base_shuf_loss - base_ok_loss,
     pct(base_win), pct(base_gen["valid_rate"]), pct(base_gen["eos_rate"]),
     f"{base_gen['avg_len']:.1f}"],
    ["SFT", sft_ok_loss, sft_shuf_loss, sft_shuf_loss - sft_ok_loss,
     pct(sft_win), pct(sft_gen["valid_rate"]), pct(sft_gen["eos_rate"]),
     f"{sft_gen['avg_len']:.1f}"],
]
print(table(["模型", "正确题目损失", "对照题目损失", "差值", "正确更低",
             "格式合规", "命中eos", "平均字数"],
            rows, align=["l", "r", "r", "r", "r", "r", "r", "r"]))
cond_gain = (sft_shuf_loss - sft_ok_loss) - (base_shuf_loss - base_ok_loss)
print(f"题目条件性差值（SFT - Base）：{cond_gain:+.3f} nat")

print("\n留出题目上的生成对比（前 4 首）：")
for (t, bt, bok, _), (_, st, sok, _) in zip(base_gen["samples"][:4], sft_gen["samples"][:4]):
    print(f"  题目：{t}")
    print(f"    Base [{'合规' if bok else '不合规'}]：{bt[:36]}")
    print(f"    SFT  [{'合规' if sok else '不合规'}]：{st[:36]}")


def _pick_sample():
    for p in test_sub:
        if len(p["title"]) <= 6:
            txt, eos, _ = generate_poem(sft_model, v, p["title"], device=dev)
            if eos and is_valid_jueju(txt):
                return p
    return test_sub[0]


pick = _pick_sample()
sample_text, sample_eos, raw_steps = generate_poem(sft_model, v, pick["title"], device=dev, record=8)
gen_steps = []
for st in raw_steps:
    cands = [[v.itos[i], pr] for i, pr in zip(st["ids"], st["probs"])]
    chosen = v.itos[st["chosen"]]
    gen_steps.append({"cands": cands, "chosen": chosen})
    if st["chosen"] == v.eos:
        break
print(f"\n回放样本（题：{pick['title']}）：{sample_text}")

rec = Rec(__file__)
rec.curve("loss", "诗 GPT SFT 的训练与验证答案损失",
          [{"name": "诗 GPT SFT · 训练", "x": [s for s, _ in hist["train"]], "y": [l for _, l in hist["train"]]},
           {"name": "诗 GPT SFT · 验证", "dash": True,
            "x": [s for s, _ in hist["val"]], "y": [l for _, l in hist["val"]]}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）"},
          marks=[{"x": best_step, "label": "最好验证损失"}],
          note=f"本机一次运行，从第 12 章 base 出发，8000 首五绝/七绝，早停保存第 {best_step} 步")
rec.bar("format_title", "Base 与 SFT 在 100 首留出诗上的格式指标",
        ["命中 <eos>", "格式合规率"],
        [{"name": "Base", "values": [base_gen["eos_rate"], base_gen["valid_rate"]]},
         {"name": "SFT", "values": [sft_gen["eos_rate"], sft_gen["valid_rate"]]}],
        y={"label": "比例", "percent": True, "min": 0, "max": 1},
        note="100 首去重留出五绝/七绝，贪心生成最多 48 字")
rec.bar("title_cond", "正确题目与对照题目下的测试集答案损失",
        ["Base", "SFT"],
        [{"name": "正确题目", "values": [base_ok_loss, sft_ok_loss]},
         {"name": "对照题目", "values": [base_shuf_loss, sft_shuf_loss]}],
        y={"label": "答案 token 交叉熵（nat/字）"},
        note=f"同一批 {n_pair} 首留出诗的正文；对照标题同长度，重字次数也相同")
rec.gen("sample", f"按题目“{pick['title']}”逐字写诗",
        prompt=list(PROMPT_FMT.format(title=pick["title"])), steps=gen_steps,
        note="SFT 诗 GPT 贪心解码，每步显示概率最高的 8 个候选字（含 <eos>）")
rec.save()
