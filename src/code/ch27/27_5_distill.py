# needs: ch24/24_4_poem_sft
# timeout: 420
"""13M 教师（第 24 章 SFT）蒸馏 3.4M 学生：只算交叉熵 vs 交叉熵 + T=2 的 KL。"""
import time

import torch
import torch.nn.functional as F

from ch24.sft import encode_sft, eval_sft_loss, generate_poem, is_valid_jueju, pad_xy, sft_poems
from common.fmt import pct, table
from common.gpt import GPTConfig, build, load
from common.paths import ckpt
from common.poems import sample, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lr_at, seed_all
from grpo import tone_checks

STEPS = 600
EVAL_EVERY = 100
B = 64
LR = 3e-4
T = 2.0
N_TRAIN = 8000
N_TEST = 100

seed_all(0)
v = vocab()
dev = device()
train_items = sample(sft_poems("train"), N_TRAIN, seed=0)
val_items = sft_poems("val")
test_items = sample(sft_poems("test"), N_TEST, seed=0)
enc = [encode_sft(v, p["title"], p["text"], mask_prompt=True) for p in train_items]
n = len(enc)

teacher, _ = load(ckpt("poem_gpt/sft.pt"), device=dev)
teacher.eval()
for p in teacher.parameters():
    p.requires_grad_(False)

cfg = GPTConfig(vocab=len(v), ctx=128, n_layer=5, n_head=6, d=192)   # 第 14 章的 3.4M 配置
seed_all(0)
init_state = build(cfg).state_dict()


def fresh_student():
    m = build(cfg).to(dev)
    m.load_state_dict(init_state)
    return m


# ANCHOR: kd
def kd_loss(student_logits, teacher_logits, y, ce, T=2.0):
    """交叉熵 + T² 倍的 KL：学生用温度 T 的软预测去对齐教师。
    student_logits/teacher_logits: [B, T, V]；y: [B, T]（-100 不算）。"""
    mask = y != -100                                        # [B, T]
    ls = F.log_softmax(student_logits.float() / T, -1)      # [B, T, V]
    lt = F.log_softmax(teacher_logits.float() / T, -1)
    kl = (lt.exp() * (lt - ls)).sum(-1)                     # [B, T]
    return ce + T * T * (kl * mask).sum() / mask.sum()
# ANCHOR_END: kd


def train_student(mode, seed=0):
    model = fresh_student()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    hist = []
    model.train()
    t0 = time.perf_counter()
    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0 or step == STEPS:
            hist.append((step, eval_sft_loss(model, val_items, v, device=dev)))
        if step == STEPS:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, STEPS, LR, warmup=50, schedule="cosine", min_ratio=0.1)
        idx = torch.randint(0, n, (B,), generator=gen).tolist()
        x, y = pad_xy([enc[i] for i in idx], v.pad, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits, ce, _ = model(x, y)
            loss = ce
            if mode == "kd":
                with torch.no_grad():
                    t_logits = teacher(x)[0]
                loss = kd_loss(logits, t_logits, y, ce, T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if dev == "cuda":
        torch.cuda.synchronize()
    return model, hist, time.perf_counter() - t0


@torch.no_grad()
def generation_metrics(model):
    """格式 = 四句五/七言且命中 <eos>；平仄只在格式合规的诗上算，和 27.3–27.5 口径一致。"""
    model.eval()
    outs = [generate_poem(model, v, p["title"], max_new=48, device=dev) for p in test_items]
    valid = [is_valid_jueju(t) and eos for t, eos, _ in outs]
    tone = 0.0
    for (t, _, _), ok in zip(outs, valid):
        if ok:
            a, b = tone_checks(t)
            tone += a / b if b else 0.0
    return {"format": sum(valid) / len(outs), "tone": tone / len(outs)}


ce_model, ce_hist, ce_sec = train_student("ce")
kd_model, kd_hist, kd_sec = train_student("kd")
ce_m, kd_m = generation_metrics(ce_model), generation_metrics(kd_model)
ce_val, kd_val = ce_hist[-1][1], kd_hist[-1][1]
t_val = eval_sft_loss(teacher, val_items, v, device=dev)
t_m = generation_metrics(teacher)

print(f"教师 13M（第 24 章 SFT），学生 3.4M（第 14 章的 5 层、d=192，随机初始化）；"
      f"{N_TRAIN} 首训练，{len(val_items)} 首验证，{STEPS} 步，学生参数 "
      f"{fmt_count(count_params(ce_model))}")
print(f"生成指标在测试集 {N_TEST} 首五绝/七绝上量；格式要求四句五/七言、标点对且命中 <eos>")
print(table(["学生", "验证答案损失", "格式合规", "平仄对位", "训练(s)"],
            [["只算 CE", f"{ce_val:.3f}", pct(ce_m["format"]), pct(ce_m["tone"]), f"{ce_sec:.1f}"],
             [f"CE + T={T:g} 的 KL", f"{kd_val:.3f}", pct(kd_m["format"]), pct(kd_m["tone"]), f"{kd_sec:.1f}"],
             ["教师（13M）", f"{t_val:.3f}", pct(t_m["format"]), pct(t_m["tone"]), "-"]],
            align=["l", "r", "r", "r", "r"]))
print(f"两条曲线的验证损失最低点：只算 CE {min(v for _, v in ce_hist):.3f}，"
      f"CE + KL {min(v for _, v in kd_hist):.3f}")

rec = Rec(__file__)
rec.curve("distill", "3.4M 学生的验证答案损失：CE 与 CE + KL",
          [{"name": "只算 CE", "x": [s for s, _ in ce_hist], "y": [v for _, v in ce_hist]},
           {"name": f"CE + T={T:g} 的 KL", "x": [s for s, _ in kd_hist], "y": [v for _, v in kd_hist]},
           {"name": "教师 13M", "dash": True, "x": [s for s, _ in ce_hist],
            "y": [t_val] * len(ce_hist)}],
          x={"label": "训练步数"}, y={"label": "验证集答案 token 交叉熵（nat/字）"},
          note=f"{N_TRAIN} 首五绝/七绝 SFT 数据，同一初始化和同一批顺序；温度 T={T:g}")
rec.bar("distill_bar", "两个学生和教师在 100 首留出诗上的生成指标",
        ["格式合规", "平仄对位"],
        [{"name": "只算 CE", "values": [ce_m["format"], ce_m["tone"]]},
         {"name": "CE + KL", "values": [kd_m["format"], kd_m["tone"]]},
         {"name": "教师 13M", "values": [t_m["format"], t_m["tone"]]}],
        y={"label": "比例", "percent": True, "min": 0, "max": 1},
        note="测试集 100 首五绝/七绝，贪心生成最多 48 字；平仄只在格式合规的诗上算")
rec.save()
