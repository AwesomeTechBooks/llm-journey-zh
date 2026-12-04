# needs: ch12/12_1_train
"""32.3 数据污染：这首诗它见过。

按体裁与字符数 1:1 匹配 60 首《唐诗三百首》有名诗与 60 首冷门 test 诗，
测量 Qwen3-0.6B-Base、Qwen3-1.7B-Base 的每字符 NLL 和首句续写 10 字符精确率，
并用诗 GPT base 在 train / 跨切分重复 test / 干净 test 上做已知真值的正对照。
"""
import collections
import gc
import random
import re
import statistics

import torch
import torch.nn.functional as F

from ch32.eval_utils import match_contamination_pairs
from common import fmt, gpt, hf
from common.paths import ckpt
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import device, seed_all

PER_FORM = 15
CONT_CHARS = 10


def split_first_clause(text):
    """取首句（含第一个标点）作为续写前缀，以及紧随其后的 CONT_CHARS 个字符作为参考。"""
    m = re.search(r"[，。？！；]", text)
    if not m:
        cut = min(6, len(text) // 2)
    else:
        cut = m.end()
    return text[:cut], text[cut : cut + CONT_CHARS]


@torch.no_grad()
def eval_hf_group(model, tok, poems, dev):
    prefix = tok("\n", add_special_tokens=False)["input_ids"]
    nlls, accs, samples_out = [], [], []
    for p in poems:
        text = p["text"]
        body = tok(text, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([prefix + body], dtype=torch.long, device=dev)
        logits = model(ids[:, :-1]).logits[0].float()
        tgt = ids[0, 1:]
        off = len(prefix) - 1
        loss = F.cross_entropy(logits[off:], tgt[off:], reduction="sum")
        nll_char = float(loss) / len(text)
        nlls.append(nll_char)

        prompt, gold = split_first_clause(text)
        gen, _ = hf.generate_steps(model, tok, prompt, steps=20, greedy=True)
        clean = re.sub(r"\s+", "", gen)[: len(gold)]
        hit = sum(a == b for a, b in zip(clean, gold))
        accs.append(hit / len(gold))
        samples_out.append((p["title"], p["author"], prompt, gold, clean, hit, nll_char))
    return nlls, accs, samples_out


@torch.no_grad()
def eval_poem_gpt_group(model, v, poems, dev):
    nlls, accs = [], []
    for p in poems:
        text = p["text"]
        body = v.encode(text)
        ids = torch.tensor([[v.eos] + body], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits, _, _ = model(ids[:, :-1])
        loss = F.cross_entropy(logits[0].float(), ids[0, 1:], reduction="sum")
        nlls.append(float(loss) / len(text))

        prompt, gold = split_first_clause(text)
        p_ids = torch.tensor([[v.eos] + v.encode(prompt)], dtype=torch.long, device=dev)
        out_ids, _ = model.generate(p_ids, steps=len(gold), greedy=True, stop=v.eos)
        got = v.decode(out_ids)[: len(gold)]
        hit = sum(a == b for a, b in zip(got, gold))
        accs.append(hit / len(gold))
    return nlls, accs


def build_poem_gpt_control(per_form=15, seed=32):
    """构造诗 GPT 的三组对照：train 60 首、干净 test 60 首（同体裁同字符数）、跨切分重复 test 诗。"""
    rng = random.Random(seed)
    train_all = load_poems("train")
    test_all = load_poems("test")
    train_texts = {p["text"] for p in train_all}
    forms = ("五绝", "七绝", "五律", "七律")

    tr_by_key = collections.defaultdict(list)
    te_clean_by_key = collections.defaultdict(list)
    seen = set()
    for p in train_all:
        if p["form"] in forms and 20 <= len(p["text"]) <= 100 and p["text"] not in seen:
            seen.add(p["text"])
            tr_by_key[(p["form"], len(p["text"]))].append(p)
    seen_te = set()
    for p in test_all:
        if p["form"] in forms and 20 <= len(p["text"]) <= 100 and p["text"] not in train_texts and p["text"] not in seen_te:
            seen_te.add(p["text"])
            te_clean_by_key[(p["form"], len(p["text"]))].append(p)

    tr_pick, te_pick = [], []
    for form in forms:
        keys = sorted(k for k in tr_by_key if k[0] == form and te_clean_by_key[k])
        pairs = []
        for k in keys:
            a, b = list(tr_by_key[k]), list(te_clean_by_key[k])
            rng.shuffle(a)
            rng.shuffle(b)
            pairs.extend(zip(a[: min(len(a), len(b))], b[: min(len(a), len(b))]))
        rng.shuffle(pairs)
        for a, b in pairs[:per_form]:
            tr_pick.append(a)
            te_pick.append(b)

    # 跨切分重复 test 诗（长度 20–100，可完整放进 ctx=128）
    te_dup_all = [p for p in test_all if p["text"] in train_texts]
    te_dup = [p for p in te_dup_all if 20 <= len(p["text"]) <= 100]
    return tr_pick, te_dup, te_pick, len(te_dup_all)


def spearman(x, y):
    """秩相关：并列值取平均秩。用来量每字符 NLL 与续写命中率是否同向。"""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def make_hist(vals_a, vals_b, lo=0.0, hi=8.0, bins=16):
    step = (hi - lo) / bins
    edges = [round(lo + i * step, 2) for i in range(bins + 1)]
    def count(vs):
        c = [0] * bins
        for x in vs:
            idx = min(bins - 1, max(0, int((x - lo) / step)))
            c[idx] += 1
        return c
    return edges, count(vals_a), count(vals_b)


def main():
    seed_all(32)
    dev = device()
    famous, obscure = match_contamination_pairs(PER_FORM, seed=32)
    tr_pick, te_dup, te_clean, n_dup_all = build_poem_gpt_control(PER_FORM, seed=32)
    print(f"配对组：有名诗 {len(famous)} 首 vs 冷门 test 诗 {len(obscure)} 首（五绝/七绝/五律/七律各 {PER_FORM} 首，同字符数）")
    print(f"诗 GPT 正对照：train {len(tr_pick)} 首、test 跨切分重复 {len(te_dup)} 首、test 干净 {len(te_clean)} 首")
    print(f"跨切分重复 test 诗共 {n_dup_all} 首，其中 {n_dup_all - len(te_dup)} 首不到 20 个字符（残句）未用")

    summary = []
    bar_seen, bar_unseen = [], []
    hist_06b = None
    examples_06b = None
    rho_06b = None

    for label, name in [("Qwen3-0.6B-Base", "Qwen3-0.6B-Base"), ("Qwen3-1.7B-Base", "Qwen3-1.7B-Base")]:
        tok, model = hf.load(name, dtype=torch.bfloat16, device=dev)
        f_nll, f_acc, f_ex = eval_hf_group(model, tok, famous, dev)
        o_nll, o_acc, _ = eval_hf_group(model, tok, obscure, dev)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        summary.append((label, "有名诗", f_nll, f_acc))
        summary.append((label, "冷门诗", o_nll, o_acc))
        bar_seen.append(statistics.mean(f_nll))
        bar_unseen.append(statistics.mean(o_nll))
        if label == "Qwen3-0.6B-Base":
            hist_06b = (f_nll, o_nll)
            examples_06b = f_ex
            rho_06b = spearman(f_nll, f_acc)

    # 诗 GPT base 正对照
    v = vocab()
    pg_model, _ = gpt.load(ckpt("poem_gpt/base.pt"), device=dev)
    pg_model.eval()
    tr_nll, tr_acc = eval_poem_gpt_group(pg_model, v, tr_pick, dev)
    dup_nll, dup_acc = eval_poem_gpt_group(pg_model, v, te_dup, dev)
    cl_nll, cl_acc = eval_poem_gpt_group(pg_model, v, te_clean, dev)
    del pg_model
    torch.cuda.empty_cache()

    summary.append(("诗 GPT base", "训练集", tr_nll, tr_acc))
    summary.append(("诗 GPT base", "测试集重复", dup_nll, dup_acc))
    summary.append(("诗 GPT base", "测试集干净", cl_nll, cl_acc))
    bar_seen.append(statistics.mean(tr_nll))
    bar_unseen.append(statistics.mean(cl_nll))

    header = ["模型", "分组", "诗数", "均值 NLL/字符", "中位 NLL/字符", "续写10字符准", "≥5字符命中"]
    rows, rec_rows = [], []
    for m_name, grp, nlls, accs in summary:
        hit5 = sum(a >= 0.5 for a in accs)
        rows.append([
            m_name, grp, len(nlls),
            f"{statistics.mean(nlls):.2f}",
            f"{statistics.median(nlls):.2f}",
            fmt.pct(statistics.mean(accs)),
            f"{hit5}/{len(accs)}",
        ])
        rec_rows.append([
            m_name, grp, len(nlls),
            round(statistics.mean(nlls), 2),
            round(statistics.median(nlls), 2),
            fmt.pct(statistics.mean(accs)),
            f"{hit5}/{len(accs)}",
        ])

    print()
    print(fmt.table(header, rows, align=["l", "l", "r", "r", "r", "r", "r"]))

    print(f"\nQwen3-0.6B-Base 有名诗 60 首上，每字符 NLL 与续写命中率的 Spearman 秩相关：{rho_06b:+.2f}")

    # 分布重叠率：冷门诗里每字符 NLL 低于有名诗中位数的比例（Qwen3-0.6B-Base）
    f_med = statistics.median(hist_06b[0])
    o_below = sum(x < f_med for x in hist_06b[1]) / len(hist_06b[1])
    print(f"\n分布重叠（Qwen3-0.6B-Base）：冷门诗里有 {fmt.pct(o_below)} 的每字符 NLL 低于有名诗中位数（{f_med:.2f}）")

    # 打印 Qwen3-0.6B-Base 在有名诗上命中最高与最低的各 2 首续写实录
    ranked = sorted(examples_06b, key=lambda x: (-x[5], x[6]))
    print("\nQwen3-0.6B-Base 有名诗首句续写实录（按命中数挑的两端各 2 首，不代表全组）：")
    for title, author, prompt, gold, got, hit, nll_c in ranked[:2] + ranked[-2:]:
        print(f"  《{title}》NLL={nll_c:.2f} | {prompt} → 应接「{gold}」 实接「{got}」({hit}/10)")

    edges, ca, cb = make_hist(hist_06b[0], hist_06b[1], lo=0.0, hi=6.5, bins=13)

    rec = Rec(__file__)
    rec.bar(
        "nll",
        "有名/见过诗与冷门/未见诗的平均每字符 NLL",
        ["Qwen3-0.6B-Base", "Qwen3-1.7B-Base", "诗 GPT base"],
        [
            {"name": "有名诗 / 训练集", "values": bar_seen},
            {"name": "冷门诗 / 干净测试集", "values": bar_unseen},
        ],
        y={"label": "平均每字符 NLL（nat）", "min": 0},
        note="前两组按体裁与总字符数 1:1 匹配（各 60 首）；诗 GPT base 为已知见过/未见的正对照",
    )
    rec.hist(
        "nll_hist",
        "有名诗与冷门诗的每字符 NLL 分布",
        edges,
        [
            {"name": "有名诗（60 首）", "counts": ca},
            {"name": "冷门诗（60 首）", "counts": cb},
        ],
        x={"label": "每字符 NLL（nat）"},
        y={"label": "诗数"},
        marks=[{"x": round(f_med, 2), "label": f"有名诗中位数 {f_med:.2f}"}],
        note=f"Qwen3-0.6B-Base，两组各 60 首；有名诗中位数 {f_med:.2f}；按每字符 NLL 分 13 档",
    )
    rec.table(
        "examples",
        "污染信号汇总：每字符 NLL 与首句续写 10 字符精确率",
        ["模型", "分组", "诗数", "均值 NLL/字符", "中位 NLL/字符", "续写 10 字符精确率", "≥5 字符命中"],
        rec_rows,
        align=["l", "l", "r", "r", "r", "r", "r"],
        note="有名诗=《唐诗三百首》首句匹配；冷门诗=同体裁同字符数；诗 GPT 重复组 54 首中用了 53 首",
    )
    rec.save()


if __name__ == "__main__":
    main()
