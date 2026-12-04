"""A.3 交叉熵和困惑度：手算对照 F.cross_entropy，以及交叉熵随正确类概率的曲线。"""
import math

import torch
import torch.nn.functional as F

from common.fmt import table
from common.rec import Rec


# ANCHOR: ce
def cross_entropy_hand(logits, targets):
    # logits: [B, V], targets: [B]
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    log_z = torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))  # log 配分函数
    log_probs = shifted - log_z                                      # [B, V]
    nll = -log_probs[torch.arange(len(targets)), targets]            # [B]
    return nll, nll.mean()
# ANCHOR_END: ce


cases = [
    ("很有把握且猜对 [4,0,0,0]", [4.0, 0.0, 0.0, 0.0], 0),
    ("较有把握且猜对 [2,1,0,0]", [2.0, 1.0, 0.0, 0.0], 0),
    ("四类均匀猜测 [0,0,0,0]", [0.0, 0.0, 0.0, 0.0], 0),
    ("很有把握但猜错 [0,4,0,0]", [0.0, 4.0, 0.0, 0.0], 0),
]

logits = torch.tensor([c[1] for c in cases], dtype=torch.float32)    # [4, 4]
targets = torch.tensor([c[2] for c in cases], dtype=torch.long)      # [4]

probs = F.softmax(logits, dim=-1)
nll_hand, mean_hand = cross_entropy_hand(logits, targets)
nll_torch = F.cross_entropy(logits, targets, reduction="none")
mean_torch = F.cross_entropy(logits, targets)

rows_rec = []
rows_txt = []
for i, (name, _, y) in enumerate(cases):
    p_y = probs[i, y].item()
    ce_h = nll_hand[i].item()
    ce_t = nll_torch[i].item()
    ppl = math.exp(ce_h)
    rows_rec.append([name, f"{p_y:.4g}", f"{ce_h:.4g}", f"{ce_t:.4g}", f"{ppl:.4g}"])
    rows_txt.append([name, f"{p_y:.4g}", f"{ce_h:.4g}", f"{ce_t:.4g}", f"{ppl:.4g}"])

batch_h = mean_hand.item()
batch_t = mean_torch.item()
batch_ppl = math.exp(batch_h)
rows_rec.append(["以上 4 条批量平均", "—", f"{batch_h:.4g}", f"{batch_t:.4g}", f"{batch_ppl:.4g}"])
rows_txt.append(["以上 4 条批量平均", "—", f"{batch_h:.4g}", f"{batch_t:.4g}", f"{batch_ppl:.4g}"])

cols = ["情形（目标类 0）", "正确类概率", "手算交叉熵", "F.cross_entropy", "困惑度"]
align = ["l", "r", "r", "r", "r"]
print(table(cols, rows_txt, align=align))
diff = (nll_hand - nll_torch).abs().max().item()
print(f"手算与 F.cross_entropy 最大绝对误差：{diff:.2e}")

# 交叉熵随正确类概率 p 的曲线：p 从 0.01 到 1.0
ps = [round(0.01 * i, 4) for i in range(1, 10)] + [round(0.02 * i, 4) for i in range(5, 51)]
ces = [-math.log(p) for p in ps]

rec = Rec(__file__)
rec.table("ce", "四个预测分布的交叉熵与困惑度", cols, rows_rec, align=align,
          note="交叉熵单位为 nat（自然对数）；困惑度 = exp(交叉熵)")
rec.curve("ce_curve", "交叉熵随正确类概率的变化",
          [{"name": "-log p", "x": ps, "y": ces}],
          x={"label": "正确类概率 p"},
          y={"label": "交叉熵（nat）", "min": 0},
          marks=[{"x": 0.25, "label": "4 类均匀 (p=0.25)"}],
          note="p 越接近 0，-log p 越陡；p = 1 时交叉熵为 0")
rec.save()
