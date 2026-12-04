# needs: ch12/12_1_train
"""33.4 线性探针：从诗 GPT 冻结隐状态里读出平仄和句中位置。"""
import random

import torch

from common import fmt, gpt
from common.paths import ckpt
from common.poems import dedup_poems, load_poems, tone_table, vocab
from common.rec import Rec
from common.train import Timer, device, seed_all
from interp import fit_linear_probe

seed_all(0)
dev = device()
v = vocab()
tt = tone_table()
model, _ = gpt.load(ckpt("poem_gpt/base.pt"), device=dev)
model.eval()

# 从去重后的训练诗里限定五/七言绝句和律诗，攒够 3000 行，按诗切分 80/20
poems = [p for p in dedup_poems(load_poems("train"))
         if p["form"] in ("五绝", "五律", "七绝", "七律") and len(p["text"]) <= model.cfg.ctx]
rng = random.Random(0)
rng.shuffle(poems)
selected, total_lines = [], 0
for p in poems:
    selected.append(p)
    total_lines += len(p["lines"])
    if total_lines >= 3000:
        break

split_at = int(len(selected) * 0.8)
tr_poems, te_poems = selected[:split_at], selected[split_at:]
n_layers = model.cfg.n_layer
layer_names = ["字嵌入", "嵌入+位置"] + [f"L{l}" for l in range(1, n_layers + 1)]


@torch.no_grad()
def extract(plist):
    feats = [[] for _ in range(n_layers + 2)]
    y_tone, y_pos, chars = [], [], []
    for p in plist:
        text = p["text"]
        ids = torch.tensor([v.encode(text)], dtype=torch.long, device=dev)
        tok_e = model.tok(ids)[0].float()
        model(ids, return_hidden=True)
        hs = [tok_e] + [h[0].float() for h in model.hiddens]
        pos_in_line = 0
        for idx_c, ch in enumerate(text):
            if ch in "，。！？；：":
                pos_in_line = 0
                continue
            if pos_in_line < 7:
                for k in range(n_layers + 2):
                    feats[k].append(hs[k][idx_c])
                y_tone.append(0 if tt.get(ch) == "平" else (1 if tt.get(ch) == "仄" else -1))
                y_pos.append(pos_in_line)
                chars.append(ch)
            pos_in_line += 1
    return [torch.stack(f) for f in feats], torch.tensor(y_tone, device=dev), torch.tensor(y_pos, device=dev), chars


with Timer() as tm:
    f_tr, yt_tr, yp_tr, c_tr = extract(tr_poems)
    f_te, yt_te, yp_te, c_te = extract(te_poems)

    mt_tr, mt_te = yt_tr >= 0, yt_te >= 0
    seen_chars = {c for c, m in zip(c_tr, mt_tr.tolist()) if m}
    unseen_mask = torch.tensor([c not in seen_chars for c, m in zip(c_te, mt_te.tolist()) if m], device=dev)

    tone_acc, tone_f1, tone_unseen = [], [], []
    pos_acc, pos_f1 = [], []
    for k in range(n_layers + 2):
        ta, tf, tpred = fit_linear_probe(f_tr[k][mt_tr], yt_tr[mt_tr], f_te[k][mt_te], yt_te[mt_te], 2, steps=300, seed=0)
        tu = float((tpred[unseen_mask] == yt_te[mt_te][unseen_mask]).float().mean())
        pa, pf, _ = fit_linear_probe(f_tr[k], yp_tr, f_te[k], yp_te, 7, steps=300, seed=0)
        tone_acc.append(ta); tone_f1.append(tf); tone_unseen.append(tu)
        pos_acc.append(pa); pos_f1.append(pf)

    # 最后一层隐状态做二维 PCA，随机抽 500 个有平仄标注的测试字
    X_last = f_te[-1][mt_te]
    y_last = yt_te[mt_te].cpu().tolist()
    c_last = [c for c, m in zip(c_te, mt_te.tolist()) if m]
    X_centered = X_last - X_last.mean(0, keepdim=True)
    _, S, Vh = torch.linalg.svd(X_centered, full_matrices=False)
    var_ratio = (S[:2].pow(2) / S.pow(2).sum()).cpu().tolist()
    coords = (X_centered @ Vh[:2].T).cpu().tolist()

rng_s = random.Random(7)
pick = rng_s.sample(range(len(c_last)), min(500, len(c_last)))
pca_points = []
for i in pick:
    pca_points.append({
        "x": coords[i][0],
        "y": coords[i][1],
        "label": c_last[i],
        "group": "平" if y_last[i] == 0 else "仄",
    })

pos_counts = [int((yp_te == c).sum()) for c in range(7)]
rand_f1 = sum(2 * c / (len(yp_te) + 7 * c) for c in pos_counts) / 7
print(f"样本：{len(selected)} 首诗（共 {total_lines} 行），按诗切分训练 {len(tr_poems)} 首 / 测试 {len(te_poems)} 首（用时 {tm.seconds:.1f} 秒）")
print(f"测试字数：位置任务 {len(yp_te)} 字（各位置计数 {pos_counts}）；平仄标注 {int(mt_te.sum())} 字（其中未见字 {int(unseen_mask.sum())} 个）")
print(f"按这个类别分布，7 类均匀随机猜测的 macro-F1 参照约 {rand_f1:.3f}")
rows = []
for k, name in enumerate(layer_names):
    rows.append([name, fmt.pct(tone_acc[k]), round(tone_f1[k], 3), fmt.pct(tone_unseen[k]),
                 fmt.pct(pos_acc[k]), round(pos_f1[k], 3)])
print(fmt.table(["表示", "平仄准确率", "平仄 F1", "未见字平仄", "位置准确率", "位置 F1"],
                rows, align=["l", "r", "r", "r", "r", "r"]))
print(f"最后一层 L6 的前两主成分方差解释率：PC1={var_ratio[0]:.1%}，PC2={var_ratio[1]:.1%}")

rec = Rec(__file__)
xs = list(range(n_layers + 2))
rec.curve("probe", "各层线性探针的 macro-F1（平仄与句中位置）",
          [{"name": "平仄（macro-F1）", "x": xs, "y": tone_f1},
           {"name": "句中位置（macro-F1）", "x": xs, "y": pos_f1}],
          x={"label": "表示层（0=字嵌入，1=嵌入+位置，2–7=L1–L6）"},
          y={"label": "测试集 macro-F1", "min": 0, "max": 1.05},
          note="诗 GPT base 冻结；按诗切分，300 步 AdamW 线性分类器")
score_view_rows = [[r[0], r[2], r[3], r[5]] for r in rows]
rec.table("scores", "各层线性探针的 macro-F1（测试集）",
          ["表示", "平仄 F1", "未见字平仄", "位置 F1"],
          score_view_rows, align=["l", "r", "r", "r"],
          note=f"训练 {len(tr_poems)} 首、测试 {len(te_poems)} 首，无同诗泄漏；F1 各类等权")
rec.scatter("pca", "最后一层隐状态的二维 PCA（按平仄着色）", pca_points,
            groups=["平", "仄"],
            x={"label": f"第 1 主成分（{var_ratio[0]:.1%}）"},
            y={"label": f"第 2 主成分（{var_ratio[1]:.1%}）"},
            labels="none",
            note="从测试诗随机抽 500 个有平仄标注的字，未对平仄做监督投影")
rec.save()
