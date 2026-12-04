"""33.1 每一层都在猜下一个字：Qwen3-0.6B 的 logit lens。"""
import torch

from common import fmt, hf
from common.rec import Rec
from common.train import Timer, device, seed_all
from interp import clean_piece, logit_lens

seed_all(0)
dev = device()
tok, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
n_layers = model.config.num_hidden_layers

PROMPTS = [
    ("诗句", "静夜思", "床前明月光，疑是地上霜。举头望明月，低头思故乡。"),
    ("诗句", "登鹳雀楼", "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"),
    ("诗句", "春晓", "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。"),
    ("问答", "各国首都", "中国的首都是北京，日本的首都是东京，法国的首都是巴黎，英国的首都是伦敦。"),
    ("问答", "自然常识", "太阳从东方升起，从西方落下。一年有春、夏、秋、冬四个季节，一周有七天。"),
    ("问答", "化学式", "水的化学式是H2O，二氧化碳的化学式是CO2，氧气的化学式是O2，食盐的化学式是NaCl。"),
    ("代码", "加法函数", "def add(a, b):\n    # 返回两个数的和\n    return a + b\nprint(add(3, 5))"),
    ("代码", "偶数循环", "for i in range(1, 6):\n    if i % 2 == 0:\n        print(i)"),
]

row_labels = ["嵌入"] + [f"L{l}" for l in range(1, n_layers + 1)]
heat_samples = []
ranks_all = []
ranks_by_cat = {"诗句": [], "问答": [], "代码": []}
max_diffs = []
frost_info = None

with Timer() as tm:
    for cat, name, text in PROMPTS:
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :40].to(dev)
        pieces = [clean_piece(tok.decode([int(i)])) for i in ids[0]]
        probs, ranks, top1_ids, top1_probs, target, mdiff = logit_lens(model, ids)
        max_diffs.append(mdiff)
        heat_samples.append({
            "name": name,
            "rows": row_labels,
            "cols": pieces,
            "values": probs.cpu().tolist(),
        })
        ranks_all.append(ranks.cpu())
        ranks_by_cat[cat].append(ranks.cpu())
        if name == "静夜思":
            pos = pieces.index("地上")
            tgt_word = clean_piece(tok.decode([int(target[pos])]))
            frost_info = (pos, tgt_word, probs[:, pos].cpu(), ranks[:, pos].cpu(),
                          [clean_piece(tok.decode([int(i)])) for i in top1_ids[:, pos].cpu()],
                          top1_probs[:, pos].cpu())

all_r = torch.cat(ranks_all, dim=1).float()                      # [L+1, total_T]
med_all = all_r.median(dim=1).values.tolist()
cat_med = {cat: torch.cat(rs, dim=1).float().median(dim=1).values.tolist()
           for cat, rs in ranks_by_cat.items()}

pos, tgt_word, f_prob, f_rank, f_top1, f_top1_p = frost_info
show_layers = [0, 1, 5, 10, 15, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28]
top1_rows = []
for l in show_layers:
    top1_rows.append([
        row_labels[l],
        f_top1[l],
        round(float(f_top1_p[l]), 4),
        round(float(f_prob[l]), 4),
        int(f_rank[l]),
    ])

print(f"模型：Qwen3-0.6B（{n_layers} 层，词表 {model.config.vocab_size}），8 条提示共 {all_r.shape[1]} 个位置，用时 {tm.seconds:.1f} 秒")
print(f"最后一层 logit lens 与模型输出最大误差：{max(max_diffs):.2e}（说明 final norm 与 lm_head 对齐无误）")
print(f"\n位置「床前明月光，疑是地上」→ 最终预测「{tgt_word}」的逐层变化：")
print(fmt.table(["层", "当层 top-1", "top-1 概率", f"「{tgt_word}」概率", f"「{tgt_word}」排名"],
                top1_rows, align=["l", "l", "r", "r", "r"], digits=4))
rank_seq = "、".join(str(int(x)) for x in f_rank)
n_back = sum(1 for a, b in zip(f_rank, f_rank[1:]) if b > a)
print(f"「{tgt_word}」逐层排名（嵌入→L{n_layers}）：{rank_seq}；其中 {n_back} 次比上一层靠后")

print("\n全部 8 条提示的最终预测中位排名（按层抽样）：")
sum_rows = [[row_labels[l], round(med_all[l], 1), round(cat_med["诗句"][l], 1),
             round(cat_med["问答"][l], 1), round(cat_med["代码"][l], 1)]
            for l in [0, 1, 5, 10, 15, 20, 22, 24, 26, 27, 28]]
print(fmt.table(["层", "全部中位数", "诗句", "问答", "代码"], sum_rows, digits=1))

rec = Rec(__file__)
rec.heat("lens", "各层对最终预测 token 的概率（logit lens）", heat_samples,
         row_label="层", col_label="输入 token", range=[0, 1], samples_label="提示",
         note="Qwen3-0.6B，每层隐状态经 final norm 与 lm_head 读出；值为该位置最终 top-1 的概率")
xs = list(range(n_layers + 1))
rec.curve("rank", "最终 top-1 token 在各层的中位排名",
          [{"name": "全部中位数", "x": xs, "y": med_all},
           {"name": "诗句", "x": xs, "y": cat_med["诗句"]},
           {"name": "问答", "x": xs, "y": cat_med["问答"]},
           {"name": "代码", "x": xs, "y": cat_med["代码"]}],
          x={"label": "层号（0 为词嵌入）"},
          y={"label": "中位排名（越小越靠前）", "log": True, "min": 1},
          note=f"8 条中文提示共 {all_r.shape[1]} 个位置的中位数，纵轴对数刻度")
top1_view_rows = [[r[0], r[1], r[3], r[4]] for r in top1_rows]
rec.table("top1", f"「疑是地上」→「{tgt_word}」的逐层 top-1",
          ["层", "当层 top-1", f"「{tgt_word}」概率", f"「{tgt_word}」排名"],
          top1_view_rows, align=["l", "l", "r", "r"],
          note="Qwen3-0.6B 单位置；L28 为模型输出")
rec.save()
