# needs: ch20/20_2_memorize
"""统计全唐诗里的重复：精确去重、MinHash 近似去重，并用本章基线模型实测跨划分数据污染。"""
import collections
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import device

PUNCT = re.compile(r"[，。？！；：]")
K = 4               # shingle 长度：4 个连续汉字
NUM_PERM = 64       # MinHash 置换数
BANDS, ROWS = 16, 4 # 16 个带 × 4 行，理论拐点 (1/16)^(1/4) = 0.5
JACCARD_TH = 0.8    # 候选对复核的 Jaccard 阈值
PRIME = np.uint64(4294967291)

poems = load_poems()
N = len(poems)
raw_texts = [p["text"] for p in poems]
nopunct = [PUNCT.sub("", s) for s in raw_texts]

# ---------------------------------------------------------------- 精确去重
by_exact = collections.defaultdict(list)
by_nopunct = collections.defaultdict(list)
for i in range(N):
    by_exact[raw_texts[i]].append(i)
    by_nopunct[nopunct[i]].append(i)

exact_groups = [g for g in by_exact.values() if len(g) > 1]
nopunct_groups = [g for g in by_nopunct.values() if len(g) > 1]
punct_only_groups = [g for g in nopunct_groups if len({raw_texts[i] for i in g}) > 1]
diff_author_groups = [g for g in nopunct_groups if len({poems[i]["author"] for i in g}) > 1]

exact_in = sum(len(g) for g in exact_groups)
exact_rm = exact_in - len(exact_groups)
np_in = sum(len(g) for g in nopunct_groups)
np_rm = np_in - len(nopunct_groups)
punct_only_in = sum(len(g) for g in punct_only_groups)
empty_cnt = len(by_nopunct.get("空", []))

# 检查训练/验证/测试跨划分精确重复（正文完全相同）
train_exact = {raw_texts[i] for i in range(N) if poems[i]["split"] == "train"}
val_poems = [poems[i] for i in range(N) if poems[i]["split"] == "val"]
test_poems = [poems[i] for i in range(N) if poems[i]["split"] == "test"]
val_leak_poems = [p for p in val_poems if p["text"] in train_exact]
val_clean_poems = [p for p in val_poems if p["text"] not in train_exact]
test_leak_cnt = sum(p["text"] in train_exact for p in test_poems)
total_leak_cnt = len(val_leak_poems) + test_leak_cnt
total_eval_cnt = len(val_poems) + len(test_poems)

# 用本章 20.2 节训好的原样基线模型在验证集流上分别量重复诗与其余验证诗的平均损失
v, dev = vocab(), device()
base_model, _ = load(ckpt("ch20/baseline_a.pt"), device=dev)
base_model.eval()
ctx = base_model.cfg.ctx

stream_ids = [v.eos]
stream_dup = [False]
for p in val_poems:
    enc = v.encode(p["text"]) + [v.eos]
    stream_ids.extend(enc)
    stream_dup.extend([p["text"] in train_exact] * len(enc))

ids_t = torch.tensor(stream_ids, dtype=torch.long)
dup_t = torch.tensor(stream_dup, dtype=torch.bool)
loss_dup_sum = loss_clean_sum = 0.0
tok_dup = tok_clean = 0
with torch.no_grad():
    for start in range(0, len(ids_t) - 1, ctx):
        end = min(start + ctx, len(ids_t) - 1)
        bx = ids_t[start:end].unsqueeze(0).to(dev)
        by = ids_t[start + 1:end + 1].unsqueeze(0).to(dev)
        mask = dup_t[start + 1:end + 1].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits, _, _ = base_model(bx)
        losses = F.cross_entropy(logits.float().view(-1, logits.size(-1)), by.view(-1), reduction="none")
        loss_dup_sum += float(losses[mask].sum())
        tok_dup += int(mask.sum())
        loss_clean_sum += float(losses[~mask].sum())
        tok_clean += int((~mask).sum())

loss_val_dup = loss_dup_sum / tok_dup
loss_val_clean = loss_clean_sum / tok_clean
loss_val_all = (loss_dup_sum + loss_clean_sum) / (tok_dup + tok_clean)
val_bias = loss_val_clean - loss_val_all

# ---------------------------------------------------------------- MinHash 近似去重
t_mh = time.perf_counter()


def minhash_candidates(texts, k=K, num_perm=NUM_PERM, bands=BANDS, rows=ROWS, seed=0):
    """4 字 shingle → 64 维 MinHash 签名 → 16×4 分带找候选重复对。"""
    shingle_sets = [{s[i:i + k] for i in range(len(s) - k + 1)} if len(s) >= k else set()
                    for s in texts]
    vocab_sh, doc_ids = {}, []
    for ss in shingle_sets:
        doc_ids.append([vocab_sh.setdefault(sh, len(vocab_sh) + 1) for sh in sorted(ss)])
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(PRIME), size=num_perm, dtype=np.uint64)
    b = rng.integers(0, int(PRIME), size=num_perm, dtype=np.uint64)
    sigs = np.full((len(texts), num_perm), np.uint32(PRIME), dtype=np.uint32)
    # ANCHOR: minhash
    for start in range(0, len(texts), 2000):                       # 分块向量化算签名
        f_sh, f_doc = [], []
        for d in range(start, min(len(texts), start + 2000)):
            f_sh.extend(doc_ids[d]); f_doc.extend([d - start] * len(doc_ids[d]))
        if f_sh:
            h = np.array(f_sh, dtype=np.uint64)[:, None]           # [M, 1]
            vals = ((h * a[None, :] + b[None, :]) % PRIME).astype(np.uint32)
            np.minimum.at(sigs[start:start + 2000], np.array(f_doc, dtype=np.int32), vals)
    cands = set()
    for bi in range(bands):                                        # 16 个带，每带 4 行打包进桶
        buckets = collections.defaultdict(list)
        band = sigs[:, bi * rows:(bi + 1) * rows]                  # [N, rows]
        for d in range(len(texts)):
            if shingle_sets[d]:
                buckets[band[d].tobytes()].append(d)
        for docs in buckets.values():
            for i in range(len(docs)):
                for j in range(i + 1, len(docs)):
                    cands.add((min(docs[i], docs[j]), max(docs[i], docs[j])))
    # ANCHOR_END: minhash
    return shingle_sets, cands

shingle_sets, cands = minhash_candidates(nopunct)

near_pairs = []
cand_exact = 0
for x, y in cands:
    if nopunct[x] == nopunct[y]:
        cand_exact += 1
    else:
        sx, sy = shingle_sets[x], shingle_sets[y]
        jac = len(sx & sy) / len(sx | sy)
        if jac > JACCARD_TH:
            near_pairs.append((jac, x, y))

# 用并查集求连通分量：分别看仅近似重复，和精确+近似合并
def clusters_from_edges(n, edges):
    parent = list(range(n))
    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    for u, v_node in edges:
        ru, rv = find(u), find(v_node)
        if ru != rv:
            parent[ru] = rv
    comp = collections.defaultdict(list)
    for u in range(n):
        comp[find(u)].append(u)
    return [g for g in comp.values() if len(g) > 1]

near_edges = [(x, y) for _, x, y in near_pairs]
near_groups = clusters_from_edges(N, near_edges)
near_in = sum(len(g) for g in near_groups)
near_rm = near_in - len(near_groups)

all_edges = [(g[0], i) for g in nopunct_groups for i in g[1:]] + near_edges
all_groups = clusters_from_edges(N, all_edges)
all_in = sum(len(g) for g in all_groups)
all_rm = all_in - len(all_groups)
mh_elapsed = time.perf_counter() - t_mh

# ---------------------------------------------------------------- 输出与例子
rows = [
    ["原始语料", 0, 0, 0, N, "0.0%"],
    ["原文完全相同", len(exact_groups), exact_in, exact_rm, N - exact_rm, pct(exact_in / N)],
    ["去标点后相同", len(nopunct_groups), np_in, np_rm, N - np_rm, pct(np_in / N)],
    ["MinHash 近似 (0.8<J<1)", len(near_groups), near_in, near_rm, N - near_rm, pct(near_in / N)],
    ["合并去重 (精确+近似)", len(all_groups), all_in, all_rm, N - all_rm, pct(all_in / N)],
]
print(f"全唐诗共 {N} 首；MinHash（{K} 字 shingle，{NUM_PERM} 置换，{BANDS}×{ROWS}）耗时 {mh_elapsed:.1f} 秒")
print(table(["去重方式", "重复组", "涉及诗数", "可删诗数", "幸存诗数", "涉及占比"], rows))
print(f"\n去标点精确重复里：不同作者 {len(diff_author_groups)} 组，仅标点差异 {len(punct_only_groups)} 组（{punct_only_in} 首），"
      f"另有 {empty_cnt} 首正文只是「空。」")
print(f"MinHash 候选对 {len(cands)} 个：其中去标点完全相同 {cand_exact} 对，近似重复（0.8<J<1）{len(near_pairs)} 对")
print(f"跨划分精确重复：验证集 {len(val_leak_poems)}/{len(val_poems)} 首、测试集 {test_leak_cnt}/{len(test_poems)} 首，"
      f"合计 {total_leak_cnt}/{total_eval_cnt} 首（{pct(total_leak_cnt / total_eval_cnt)}）正文在训练集出现过")

leak_rows = [
    ["与训练集重复", len(val_leak_poems), tok_dup, pct(tok_dup / (tok_dup + tok_clean)), round(loss_val_dup, 3)],
    ["其余验证诗", len(val_clean_poems), tok_clean, pct(tok_clean / (tok_dup + tok_clean)), round(loss_val_clean, 3)],
    ["全部验证集（加权）", len(val_poems), tok_dup + tok_clean, "100.0%", round(loss_val_all, 3)],
]
print(f"\n数据污染对验证损失的影响（本章 20.2 节基线模型，两组差 {loss_val_clean - loss_val_dup:.3f}，"
      f"验证集偏乐观 {val_bias:.3f} nat/字）：")
print(table(["验证子集", "诗数", "token 数", "占比", "平均损失"], leak_rows))

print("\n同一首诗挂在不同作者名下（节选）：")
shown = 0
for g in sorted(diff_author_groups, key=lambda x: (-len(x), x[0])):
    if len(nopunct[g[0]]) < 16:
        continue
    authors = " / ".join(f"{poems[i]['author']}({poems[i]['split']})" for i in g)
    print(f"  [{len(g)}次] {raw_texts[g[0]][:24]}…  -> {authors}")
    shown += 1
    if shown == 4:
        break

print("\n仅标点不同的重复（节选）：")
for g in punct_only_groups[:2]:
    a_i, b_i = g[0], next(i for i in g[1:] if raw_texts[i] != raw_texts[g[0]])
    print(f"  [{poems[a_i]['author']}] {raw_texts[a_i][:24]}…")
    print(f"  [{poems[b_i]['author']}] {raw_texts[b_i][:24]}…")

print("\nMinHash 找到的近似重复（节选，0.8<J<1，括号内为去标点后首处字面差异附近）：")
near_pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
for jac, x, y in near_pairs[:4]:
    sx, sy = nopunct[x], nopunct[y]
    pos = next((i for i, (ca, cb) in enumerate(zip(sx, sy)) if ca != cb), min(len(sx), len(sy)))
    lo = max(0, pos - 4)
    print(f"  J={jac:.3f} | {poems[x]['author']}《{poems[x]['title'][:10]}》："
          f"「{sx[lo:lo + 12]}」 vs 「{sy[lo:lo + 12]}」")

# ---------------------------------------------------------------- 录制
rec = Rec(__file__)
rec.table("dedup", "全唐诗精确与近似去重统计",
          ["去重方式", "重复组", "涉及诗数", "可删诗数", "幸存诗数", "涉及占比"],
          rows, align=["l", "r", "r", "r", "r", "r"],
          note=f"全部 {N} 首全唐诗；MinHash 采用 {K} 字 shingle、{NUM_PERM} 置换、{BANDS}×{ROWS} 分带，复核 0.8 < J < 1")
rec.table("leak", "跨划分数据污染对验证损失的影响（nat/字）",
          ["验证子集", "诗数", "token 数", "占比", "平均损失"],
          leak_rows, align=["l", "r", "r", "r", "r"],
          note=f"用本章 20.2 节原样基线在 1,383 首验证集上逐字精确求交叉熵；污染使全部验证损失偏乐观 {val_bias:.3f} nat/字")
rec.save()
