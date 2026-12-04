# needs: ch12/12_1_train
"""32.1 困惑度：先统一单位。

同一批 200 首测试集唐诗，分别用诗 GPT base、Qwen3-0.6B-Base、Qwen3-0.6B（instruct）
和 gpt2 算总 NLL，再分别按 token、按字、按 UTF-8 字节归一化成困惑度。
"""
import gc
import math

import torch
import torch.nn.functional as F

from common import fmt, gpt, hf
from common.paths import ckpt
from common.poems import dedup_poems, load_poems, sample, vocab
from common.rec import Rec
from common.train import device, seed_all

N_POEMS = 200


# ANCHOR: ppl_units
def summarize_ppl(total_nll, n_tok, n_char, n_byte):
    """同一份总负对数似然（nat），按 token、字符、字节三种分母换算困惑度。"""
    return {
        "tok_per_char": n_tok / n_char,
        "ppl_tok": math.exp(total_nll / n_tok),
        "ppl_char": math.exp(total_nll / n_char),
        "ppl_byte": math.exp(total_nll / n_byte),
    }
# ANCHOR_END: ppl_units


@torch.no_grad()
def eval_poem_gpt(poems, dev):
    v = vocab()
    model, _ = gpt.load(ckpt("poem_gpt/base.pt"), device=dev)
    model.eval()
    total_nll, n_tok, n_unk = 0.0, 0, 0
    per_poem = []
    for p in poems:
        body = v.encode(p["text"])
        n_unk += sum(i == v.unk for i in body)
        ids = torch.tensor([[v.eos] + body], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits, _, _ = model(ids[:, :-1])
        loss = F.cross_entropy(logits[0].float(), ids[0, 1:], reduction="sum")
        total_nll += float(loss)
        n_tok += len(body)
        per_poem.append((float(loss), len(p["text"])))
    del model
    torch.cuda.empty_cache()
    return total_nll, n_tok, n_unk, per_poem


@torch.no_grad()
def eval_hf(model_name, poems, dev):
    tok, model = hf.load(model_name, dtype=torch.bfloat16, device=dev)
    prefix = tok("\n", add_special_tokens=False)["input_ids"]
    total_nll, n_tok = 0.0, 0
    for p in poems:
        body = tok(p["text"], add_special_tokens=False)["input_ids"]
        ids = torch.tensor([prefix + body], dtype=torch.long, device=dev)
        logits = model(ids[:, :-1]).logits[0].float()
        tgt = ids[0, 1:]
        # 只累加正文 token 的 NLL（跳过前缀本身内部预测，若前缀超过 1 个 token）
        offset = len(prefix) - 1
        loss = F.cross_entropy(logits[offset:], tgt[offset:], reduction="sum")
        total_nll += float(loss)
        n_tok += len(body)
    sample_tok = len(tok(poems[0]["text"], add_special_tokens=False)["input_ids"])
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return total_nll, n_tok, sample_tok


def main():
    seed_all(32)
    dev = device()
    # test 内去重后挑 20–120 字符的测试集诗，使每首都能完整放进诗 GPT 的 ctx=128
    pool = [p for p in dedup_poems(load_poems("test")) if 20 <= len(p["text"]) <= 120]
    poems = sample(pool, N_POEMS, seed=32)
    total_chars = sum(len(p["text"]) for p in poems)
    total_bytes = sum(len(p["text"].encode("utf-8")) for p in poems)
    n_han = sum(1 for p in poems for ch in p["text"] if "\u4e00" <= ch <= "\u9fff")
    train_texts = {p["text"] for p in load_poems("train")}
    print(f"测试集内部去重抽样：{len(poems)} 首诗，共 {total_chars} 个字符（含标点，其中汉字 {n_han} 个），{total_bytes} 字节（UTF-8）")

    results = []
    # 1. 诗 GPT base（字符级）
    poem_nll, n_tok, n_unk, per_poem = eval_poem_gpt(poems, dev)
    st = summarize_ppl(poem_nll, n_tok, total_chars, total_bytes)
    results.append(("诗 GPT base", n_tok, poem_nll, st))
    ex_counts = [("诗 GPT base", len(poems[0]["text"]))]

    # 2–4. 开源模型（BPE）
    for label, name in [
        ("Qwen3-0.6B-Base", "Qwen3-0.6B-Base"),
        ("Qwen3-0.6B", "Qwen3-0.6B"),
        ("gpt2", "gpt2"),
    ]:
        nll, n_tok, s_tok = eval_hf(name, poems, dev)
        st = summarize_ppl(nll, n_tok, total_chars, total_bytes)
        results.append((label, n_tok, nll, st))
        ex_counts.append((label, s_tok))

    header = ["模型", "token 数", "token/字符", "总 NLL", "每 token PPL", "每字符 PPL", "每字节 PPL"]
    rows = []
    rec_rows = []
    for label, n_tok, nll, st in results:
        rows.append([
            label,
            n_tok,
            f"{st['tok_per_char']:.2f}",
            f"{nll:.0f}",
            f"{st['ppl_tok']:.4g}",
            f"{st['ppl_char']:.4g}",
            f"{st['ppl_byte']:.2f}",
        ])
        rec_rows.append([
            label,
            n_tok,
            round(st["tok_per_char"], 2),
            st["ppl_tok"],
            st["ppl_char"],
            round(st["ppl_byte"], 2),
        ])
    print()
    print(fmt.table(header, rows, align=["l", "r", "r", "r", "r", "r", "r"]))
    print(f"\n说明：诗 GPT 字符表外 <unk> 共 {n_unk} 个字符（占 {fmt.pct(n_unk / total_chars, 2)}）。")
    n_dup = sum(p["text"] in train_texts for p in poems)
    dup_nll = sum(ni for (ni, _), p in zip(per_poem, poems) if p["text"] in train_texts)
    dup_chars = sum(c for (_, c), p in zip(per_poem, poems) if p["text"] in train_texts)
    clean_nll = poem_nll - dup_nll
    clean_chars = total_chars - dup_chars
    print(f"其中 {n_dup} 首正文在训练集里出现过：诗 GPT 每字符 PPL {math.exp(dup_nll / dup_chars):.2f}；"
          f"其余 {len(poems) - n_dup} 首 {math.exp(clean_nll / clean_chars):.2f}（表里 {math.exp(poem_nll / total_chars):.2f} 是两组混合）。")
    first = poems[0]
    ex_str = "，".join(f"{k} {n} 个" for k, n in ex_counts)
    print(f"首例《{first['title']}》（{len(first['text'])} 个字符，{len(first['text'].encode('utf-8'))} 字节）分词：{ex_str}。")

    rec = Rec(__file__)
    rec.table(
        "units",
        "四个模型在 200 首测试诗上的三种困惑度",
        ["模型", "token 数", "每字符 token", "每 token 困惑度", "每字符困惑度", "每字节困惑度"],
        rec_rows,
        align=["l", "r", "r", "r", "r", "r"],
        note=f"200 首 test 诗（test 内去重；共 {total_chars} 个字符、{total_bytes} 字节，含标点）；正文前加一个 token 作为上下文",
    )
    rec.bar(
        "ppl",
        "按 token 算与按字符算的困惑度（对数纵轴）",
        [r[0] for r in results],
        [
            {"name": "按 token 困惑度", "values": [r[3]["ppl_tok"] for r in results]},
            {"name": "按字符困惑度", "values": [r[3]["ppl_char"] for r in results]},
        ],
        y={"label": "困惑度（对数）", "log": True},
        note="同一批 200 首测试诗；蓝柱分母是 token 数，橙柱分母是字符数（含标点）",
    )
    rec.save()


if __name__ == "__main__":
    main()
