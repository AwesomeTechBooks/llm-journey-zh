# needs: ch16/16_1_position_types
"""走出训练窗口：按长度、按位置和按起始偏移（平移）评测三种位置编码。"""
import torch
import torch.nn.functional as F

from common import fmt, gpt, poems, train
from common.paths import ckpt
from common.rec import Rec

KINDS = [
    ("learned", "learned（可学习）"),
    ("sin", "sin（正弦）"),
    ("rope", "RoPE（旋转）"),
]
LENGTHS = [128, 160, 192, 256, 384]
MAX_LEN = max(LENGTHS)
BIN = 16
N_SEQS = 256
EVAL_BS = 32
SHIFT_LEN = 96
SHIFT_START = 384

dev = train.device()
val_toks = poems.lm_tokens("val")

# 固定种子抽同一批长序列，所有长度与位置统计共用这份验证窗口
g = torch.Generator().manual_seed(1234)
xs, ys = train.lm_batches(val_toks, N_SEQS, MAX_LEN, gen=g, device="cpu")


@torch.no_grad()
def eval_per_position(model, x_cpu, y_cpu, length):
    """在指定长度上返回 (整体平均损失, 每个位置的平均损失 [length])。"""
    model.eval()
    pos_sum = torch.zeros(length, dtype=torch.float64)
    for i in range(0, len(x_cpu), EVAL_BS):
        xb = x_cpu[i:i + EVAL_BS, :length].to(dev)
        yb = y_cpu[i:i + EVAL_BS, :length].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits, _, _ = model(xb)
        losses = F.cross_entropy(logits.float().transpose(1, 2), yb, reduction="none")  # [B, L]
        pos_sum += losses.double().sum(dim=0).cpu()
    per_pos = (pos_sum / len(x_cpu)).tolist()
    return sum(per_pos) / length, per_pos


# ANCHOR: shift_test
@torch.no_grad()
def shift_eval(model, x_cpu, y_cpu, start):
    """把同一批短序列放到位置 start 处（用 fp32 算，避免低精度舍入掩盖差值）。"""
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(x_cpu), EVAL_BS):
        xb = x_cpu[i:i + EVAL_BS, :SHIFT_LEN].to(dev)
        yb = y_cpu[i:i + EVAL_BS, :SHIFT_LEN].to(dev)
        logits, loss, _ = model(xb, yb, start=start)
        tot += float(loss) * len(xb)
        n += len(xb)
    return tot / n
# ANCHOR_END: shift_test


by_len = {}
pos_series = []
shift_rows = []
learned_err_len = None
learned_err_shift = None

x_shift, y_shift = xs[:128, :SHIFT_LEN], ys[:128, :SHIFT_LEN]

for kind, label in KINDS:
    model, _ = gpt.load(ckpt(f"ch16/pos_{kind}.pt"), device=dev)
    by_len[kind] = {}

    if kind == "learned":
        mean_128, per_pos_128 = eval_per_position(model, xs, ys, 128)
        by_len[kind][128] = mean_128
        for L in LENGTHS[1:]:
            by_len[kind][L] = None
        bins_x = [b + BIN for b in range(0, 128, BIN)]
        bins_y = [sum(per_pos_128[b:b + BIN]) / BIN for b in range(0, 128, BIN)]
        pos_series.append({"name": label, "x": bins_x, "y": bins_y})

        l0 = shift_eval(model, x_shift, y_shift, start=0)
        # 在 CPU 上实际触发越界，避免 CUDA device-side assert 影响后续 GPU 计算
        model_cpu = model.to("cpu")
        try:
            model_cpu(xs[:1, :129])
        except IndexError as e:
            learned_err_len = f"{type(e).__name__}: {e}"
        try:
            model_cpu(x_shift[:1], start=SHIFT_START)
        except IndexError as e:
            learned_err_shift = f"{type(e).__name__}: {e}"
        shift_rows.append([label, round(l0, 3), "越界", "—"])
    else:
        for L in LENGTHS:
            mean_l, per_pos = eval_per_position(model, xs, ys, L)
            by_len[kind][L] = mean_l
            if L == MAX_LEN:
                bins_x = [b + BIN for b in range(0, MAX_LEN, BIN)]
                bins_y = [sum(per_pos[b:b + BIN]) / BIN for b in range(0, MAX_LEN, BIN)]
                pos_series.append({"name": label, "x": bins_x, "y": bins_y})
        l0 = shift_eval(model, x_shift, y_shift, start=0)
        l_sh = shift_eval(model, x_shift, y_shift, start=SHIFT_START)
        diff = abs(l_sh - l0)
        diff_str = f"{diff:.2e}" if diff < 1e-3 else f"{diff:+.3f}"
        shift_rows.append([label, round(l0, 3), round(l_sh, 3), diff_str])

len_rows = []
for kind, label in KINDS:
    len_rows.append([label] + ["—" if by_len[kind][L] is None else round(by_len[kind][L], 3) for L in LENGTHS])

print("不同测试长度的验证损失（训练窗口 128）：")
print(fmt.table(["位置编码"] + [str(L) for L in LENGTHS], len_rows))
print(f"learned 长度 129 实测报错：{learned_err_len}")
print(f"learned 平移到 {SHIFT_START} 实测报错：{learned_err_shift}")
print(f"\n平移测试（同一批 128 段、长 {SHIFT_LEN} 字，fp32）：")
print(fmt.table(["位置编码", "位置 0", f"位置 {SHIFT_START}", "绝对差值"],
                shift_rows, align=["l", "r", "r", "r"]))

rec = Rec(__file__)
rec.curve("loss_by_position", "长度 384 上各位置的平均验证损失", pos_series,
          x={"label": "序列位置（每 16 字平均）"}, y={"label": "交叉熵（nat/字）"},
          marks=[{"x": 128, "label": "训练窗口 128"}],
          note=f"256 条验证序列；learned 超过 128 索引越界，仅画至 128")
rec.bar("val_by_length", "sin 与 RoPE 在不同长度上的验证损失",
        [str(L) for L in LENGTHS],
        [{"name": "sin（正弦）", "values": [by_len["sin"][L] for L in LENGTHS]},
         {"name": "RoPE（旋转）", "values": [by_len["rope"][L] for L in LENGTHS]}],
        y={"label": "交叉熵（nat/字）", "min": 0},
        note="learned 仅在 128 有定义（4.525），未画入柱图")
rec.table("shift", f"位置 0 与位置 {SHIFT_START} 的验证损失（{SHIFT_LEN} 字）",
          ["位置编码", "位置 0", f"位置 {SHIFT_START}", "绝对差值"],
          shift_rows, align=["l", "r", "r", "r"],
          note="同一批 128 段验证文本；两列只差起点，fp32 计算")
rec.save()
