# needs: ch16/16_1_position_types
"""位置插值（PI）：先把 RoPE 位置除以 2（不微调与弄坏它），再在 256 长度上微调。"""
import torch

from common import fmt, gpt, poems, train
from common.paths import ckpt
from common.rec import Rec

LENGTHS = [128, 192, 256]
FT_STEPS = 300
EVAL_EVERY = 50
WARMUP = 30
FT_BATCH = 32       # 32 × 256 = 8192 token/步，与预训练 64 × 128 相同
FT_LR = 3e-4

dev = train.device()
train_toks = poems.lm_tokens("train")
val_toks = poems.lm_tokens("val")
rope_ckpt = ckpt("ch16/pos_rope.pt")


def eval_lengths(model):
    # 与 train_lm 内部 lm_eval 使用完全相同的批大小与种子，保证表与曲线的 256 损失一致
    return [train.lm_eval(model, val_toks, L, batch_size=64, batches_n=20, seed=1234, device=dev) for L in LENGTHS]


rows = []

# 1. 原始 RoPE（scale=1）
m_orig, _ = gpt.load(rope_ckpt, device=dev)
orig_vals = eval_lengths(m_orig)
rows.append(["原始 RoPE (scale=1)"] + [round(x, 3) for x in orig_vals])

# 2. 零样本位置插值（scale=2，不微调）
m_pi0, _ = gpt.load(rope_ckpt, device=dev, ctx=256, rope_scale=2.0)
rows.append(["零样本 PI (scale=2)"] + [round(x, 3) for x in eval_lengths(m_pi0)])

# 3. 弄坏它：零样本 scale=4，不微调
m_bad, _ = gpt.load(rope_ckpt, device=dev, ctx=256, rope_scale=4.0)
rows.append(["零样本 PI (scale=4)"] + [round(x, 3) for x in eval_lengths(m_bad)])

# ANCHOR: pi_finetune
# 4. 位置插值 + 256 长度微调（scale=2）
train.seed_all(0)
m_pi, _ = gpt.load(rope_ckpt, device=dev, ctx=256, rope_scale=2.0)
h_pi = train.train_lm(m_pi, train_toks, val_toks, steps=FT_STEPS, batch_size=FT_BATCH,
                      lr=FT_LR, warmup=WARMUP, eval_every=EVAL_EVERY, seed=0, device=dev)
# ANCHOR_END: pi_finetune
rows.append([f"PI 微调 {FT_STEPS} 步 (scale=2)"] + [round(x, 3) for x in eval_lengths(m_pi)])

# 5. 对照：不插值（scale=1），直接用 256 长度微调同样步数
train.seed_all(0)
m_ext, _ = gpt.load(rope_ckpt, device=dev, ctx=256, rope_scale=1.0)
h_ext = train.train_lm(m_ext, train_toks, val_toks, steps=FT_STEPS, batch_size=FT_BATCH,
                       lr=FT_LR, warmup=WARMUP, eval_every=EVAL_EVERY, seed=0, device=dev)
rows.append([f"直接微调 {FT_STEPS} 步 (scale=1)"] + [round(x, 3) for x in eval_lengths(m_ext)])

print(f"微调配置：ctx=256，batch={FT_BATCH}，{FT_STEPS} 步，lr={FT_LR}，warmup={WARMUP}")
print(fmt.table(["设置", "长度 128", "长度 192", "长度 256"], rows))
print(f"耗时：PI 微调 {h_pi['seconds']:.1f}s，直接微调 {h_ext['seconds']:.1f}s")

rec = Rec(__file__)
rec.curve("val_loss", "256 长度微调过程中的验证损失",
          [{"name": "PI 微调 (scale=2)", "x": [s for s, _ in h_pi["val"]], "y": [l for _, l in h_pi["val"]]},
           {"name": "直接微调 (scale=1)", "x": [s for s, _ in h_ext["val"]], "y": [l for _, l in h_ext["val"]]}],
          x={"label": "微调步数"},
          y={"label": "交叉熵（nat/字）",
             "ref": [{"y": orig_vals[0], "label": f"原始模型 128 窗口内 ({orig_vals[0]:.3f})"}]},
          note=f"起点都是 16.1 的 RoPE 检查点；每步 {FT_BATCH}×256 token")
rec.table("lengths", "不同插值与微调设置下的验证损失",
          ["设置", "长度 128", "长度 192", "长度 256"], rows,
          align=["l", "r", "r", "r"],
          note="每个长度固定种子抽 1280 段验证文本")
rec.save()
