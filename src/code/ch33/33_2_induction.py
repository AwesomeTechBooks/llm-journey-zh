# needs: ch12/12_1_train
"""33.2 induction head：在重复随机序列上搜出负责“照前文续写”的注意力头。"""
import json

import torch
import torch.nn.functional as F

from common import fmt, gpt, hf
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import Timer, device, seed_all
from interp import (induction_scores, make_repeated_seqs, prev_token_scores,
                    uniform_induction_baseline)

seed_all(0)
dev = device()
L, R, N = 8, 4, 20
T = L * R
unif = uniform_induction_baseline(L, R)

# 1. 先在 13M 诗 GPT base 上测量
v = vocab()
poem_pool = [i for i in range(4, 1000) if v.itos[i] not in "，。！？、；：“”‘’（）《》\n "]
p_rep, p_shuf = make_repeated_seqs(poem_pool, N, L, R, seed=42)
p_rep_d, p_shuf_d = p_rep.to(dev), p_shuf.to(dev)

poem_model, _ = gpt.load(ckpt("poem_gpt/base.pt"), device=dev)
poem_model.eval()
with Timer() as tm1, torch.no_grad():
    p_lg, _, p_atts = poem_model(p_rep_d, return_attn=True)
    _, _, p_atts_s = poem_model(p_shuf_d, return_attn=True)
p_ind = induction_scores(p_atts, L, R).cpu()
p_sh = induction_scores(p_atts_s, L, R).cpu()
p_loss1 = float(F.cross_entropy(p_lg[:, :L - 1].reshape(-1, len(v)), p_rep_d[:, 1:L].reshape(-1)))
# 第 2–4 份：预测位置 L-1..T-2，目标是 L..T-1，正好覆盖完整的第 2–4 份
p_loss2 = float(F.cross_entropy(p_lg[:, L - 1:T - 1].reshape(-1, len(v)), p_rep_d[:, L:T].reshape(-1)))
del poem_model, p_atts, p_atts_s
torch.cuda.empty_cache()

# 2. 用完全相同的中文重复序列方案测量 Qwen3-0.6B
tok, qwen = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev, attn_implementation="eager")
q_chars = list("山水风云花月松竹梅兰琴棋书画春夏秋冬南北东西天地日月星辰江河湖海霜雪烟雨草木鸟兽金石玉帛")
q_pool = []
for c in q_chars:
    ids = tok(c, add_special_tokens=False)["input_ids"]
    if len(ids) == 1 and ids[0] not in q_pool:
        q_pool.append(ids[0])
q_rep, q_shuf = make_repeated_seqs(q_pool, N, L, R, seed=42)
q_rep_d, q_shuf_d = q_rep.to(dev), q_shuf.to(dev)

with Timer() as tm2, torch.no_grad():
    q_out = qwen(q_rep_d, output_attentions=True)
    q_out_s = qwen(q_shuf_d, output_attentions=True)
q_ind = induction_scores(q_out.attentions, L, R).cpu()
q_sh = induction_scores(q_out_s.attentions, L, R).cpu()
q_prev = prev_token_scores(q_out.attentions).cpu()
V_q = q_out.logits.shape[-1]
q_loss1 = float(F.cross_entropy(q_out.logits[:, :L - 1].float().reshape(-1, V_q), q_rep_d[:, 1:L].reshape(-1)))
q_loss2 = float(F.cross_entropy(q_out.logits[:, L - 1:T - 1].float().reshape(-1, V_q), q_rep_d[:, L:T].reshape(-1)))

# 排序（按 induction score 从高到低）
p_flat = sorted([(float(p_ind[l, h]), float(p_sh[l, h]), l, h)
                 for l in range(p_ind.shape[0]) for h in range(p_ind.shape[1])], reverse=True)
q_flat = sorted([(float(q_ind[l, h]), float(q_sh[l, h]), l, h)
                 for l in range(q_ind.shape[0]) for h in range(q_ind.shape[1])], reverse=True)
q_prev_flat = sorted([(float(q_prev[l, h]), l, h)
                      for l in range(q_prev.shape[0]) for h in range(q_prev.shape[1])], reverse=True)

# 保存头部坐标给 33.3 使用
meta = {
    "L": L, "R": R, "q_pool": q_pool, "poem_pool": poem_pool,
    "qwen_top": [[l, h, round(s, 4), round(sh, 4)] for s, sh, l, h in q_flat[:10]],
    "qwen_mid": [[l, h, round(s, 4), round(sh, 4)]
                 for s, sh, l, h in q_flat[len(q_flat) // 2 - 5:len(q_flat) // 2 + 5]],
    "poem_top_diff": sorted([[l, h, round(float(p_ind[l, h]), 4), round(float(p_sh[l, h]), 4)]
                             for l in range(p_ind.shape[0]) for h in range(p_ind.shape[1])],
                            key=lambda x: x[2] - x[3], reverse=True)[:5],
}
ckpt("ch33/induction_heads.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"实验设置：{N} 条长 {L} 的互异随机汉字序列，每条重复 {R} 次（共 {T} token）；均匀基线 = {unif:.4f}")
print(f"诗 GPT base（6×6）：首份损失 {p_loss1:.3f} → 第 2–4 份 {p_loss2:.3f}（用时 {tm1.seconds:.1f} 秒）")
print(fmt.table(["头（诗 GPT）", "重复序列", "打乱对照", "差值"],
                [[f"L{l+1}H{h}", s, sh, s - sh] for s, sh, l, h in p_flat[:5]]))

print(f"\nQwen3-0.6B（28×16）：首份损失 {q_loss1:.3f} → 第 2–4 份 {q_loss2:.3f}（用时 {tm2.seconds:.1f} 秒）")
print(fmt.table(["头（Qwen3）", "重复序列", "打乱对照", "差值"],
                [[f"L{l+1}H{h}", s, sh, s - sh] for s, sh, l, h in q_flat[:8]]))
print("前一个 token 头（看 t-1 权重最高的前 3 个头）：" +
      "，".join(f"L{l+1}H{h}={s:.3f}" for s, l, h in q_prev_flat[:3]))

# 录制视图
best_l, best_h = q_flat[0][2], q_flat[0][3]
att_rep0 = q_out.attentions[best_l][0, best_h].float().cpu().tolist()
att_shuf0 = q_out_s.attentions[best_l][0, best_h].float().cpu().tolist()
toks_rep0 = [f"{i}:{tok.decode([int(t)])}" for i, t in enumerate(q_rep[0])]
toks_shuf0 = [f"{i}:{tok.decode([int(t)])}" for i, t in enumerate(q_shuf[0])]

rec = Rec(__file__)
rec.heat("scores", "各层各头的 induction score",
         [{"name": "Qwen3-0.6B（28×16）",
           "rows": [f"L{l+1}" for l in range(q_ind.shape[0])],
           "cols": [f"H{h}" for h in range(q_ind.shape[1])],
           "values": q_ind.tolist()},
          {"name": "诗 GPT base（6×6）",
           "rows": [f"L{l+1}" for l in range(p_ind.shape[0])],
           "cols": [f"H{h}" for h in range(p_ind.shape[1])],
           "values": p_ind.tolist()}],
         row_label="层", col_label="注意力头", range=[0, 1], samples_label="模型",
         note=f"20 条长 {L} 随机汉字序列重复 {R} 次；均匀注意力基线 {unif:.3f}")
top8 = q_flat[:8]
rec.bar("heads", "得分最高的 8 个头：重复序列 vs 打乱重复",
        [f"L{l+1}H{h}" for _, _, l, h in top8],
        [{"name": "重复序列", "values": [s for s, _, _, _ in top8]},
         {"name": "打乱重复（对照）", "values": [sh for _, sh, _, _ in top8]}],
        y={"label": "induction score", "min": 0, "max": 1},
        note=f"Qwen3-0.6B 前 8 个头；{N} 条长 {L} 序列重复 {R} 次，第 2–4 份打乱作对照；均匀基线 {unif:.4f}")
rec.heat("best_head", f"最强头 L{best_l+1}H{best_h} 的注意力权重（32×32）",
         [{"name": "重复序列", "rows": toks_rep0, "cols": toks_rep0, "values": att_rep0},
          {"name": "打乱重复（对照）", "rows": toks_shuf0, "cols": toks_shuf0, "values": att_shuf0}],
         row_label="当前位置（查询）", col_label="历史位置（键）", range=[0, 1], samples_label="输入",
         note="第 1 条测试序列；Qwen3-0.6B 的 32×32 注意力矩阵")
rec.save()
