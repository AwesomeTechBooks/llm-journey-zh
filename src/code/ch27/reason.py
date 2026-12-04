"""第 27 章共用：自己生成的算术题、答案抽取、逐 token 生成和计时。

题目和答案都由 make_questions() 生成，答案可以用 Python 直接算出来，不靠人判。
"""
import random
import re
import time

import torch

from common.train import Timer

# ANCHOR: questions
def make_questions(n=30, seed=0):
    """生成 n 道可验证的算术/应用题，答案都是整数。按 seed 固定，每次一样。"""
    rng = random.Random(seed)
    kinds = ["加", "减", "两步", "两步", "应用", "应用", "应用"]
    out = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        if kind == "加":
            a, b = rng.randint(23, 98), rng.randint(17, 89)
            q, ans = f"计算：{a} + {b} = ?", a + b
        elif kind == "减":
            a, b = rng.randint(45, 99), rng.randint(12, 44)
            q, ans = f"计算：{a} - {b} = ?", a - b
        elif kind == "两步":
            a, b, c = rng.randint(20, 60), rng.randint(10, 40), rng.randint(5, 35)
            if i % 2:
                q, ans = f"计算：{a} + {b} - {c} = ?", a + b - c
            else:
                q, ans = f"计算：{a} - {b} + {c} = ?", a - b + c
        else:
            if i % 3 == 0:
                a, b, c = rng.randint(18, 46), rng.randint(5, 17), rng.randint(6, 19)
                q = (f"书架上有 {a} 本书，借出 {b} 本，又放进 {c} 本。"
                     f"现在书架上有多少本书？")
                ans = a - b + c
            elif i % 3 == 1:
                a, b = rng.randint(12, 28), rng.randint(3, 9)
                q = f"每盒有 {a} 支笔，{b} 盒一共有多少支笔？"
                ans = a * b
            else:
                a, b, c = rng.randint(30, 80), rng.randint(8, 25), rng.randint(5, 30)
                q = (f"小明有 {a} 元，买文具花了 {b} 元，妈妈又给了他 {c} 元。"
                     f"现在他有多少元？")
                ans = a - b + c
        out.append({"kind": kind, "q": q, "answer": ans})
    return out
# ANCHOR_END: questions

# ANCHOR: extract
def extract_answer(text):
    """优先取 \\boxed{...}；没有就取最后一个阿拉伯数字。抽不到返回 None。"""
    m = re.findall(r"\\boxed\s*\{([^{}]*)\}", text)
    if m:
        nums = re.findall(r"-?\d+", m[-1])
        if nums:
            return int(nums[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None
# ANCHOR_END: extract


def show_token(tok, i):
    """单个 token 解码成能放在图上的短标签。"""
    s = tok.decode([int(i)])
    if s == "":
        return "∅"
    return s.replace("\n", "⏎").replace("\t", "⇥")


@torch.no_grad()
def generate(model, tok, prompt, max_new=100, record_k=0, record_steps=None,
             temperature=1.0, top_p=1.0, top_k=0, seed=0):
    """按给定参数采样生成，带 KV cache；计时从 prefill 之前开始。
    返回（生成 token 列表、文字、秒数、每步候选）。

    record_k>0 时记录每一步概率最高的 record_k 个 token；record_steps 限制生成步数
    （只录一段前缀时用）。temperature<=0 时退回贪心。"""
    g = torch.Generator(device=model.device).manual_seed(seed)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    if model.device.type == "cuda":
        torch.cuda.synchronize()                     # prefill 也要算进单题耗时
    t0 = time.perf_counter()
    out = model(ids, use_cache=True)
    past, logits = out.cache, out.logits[0, -1].float()
    new, steps = [], []
    limit = record_steps or max_new
    for _ in range(min(max_new, limit)):
        p = logits.softmax(-1)
        if record_k:
            top = p.topk(record_k)
            steps.append({"cands": [[show_token(tok, i), float(v)]
                                    for v, i in zip(top.values, top.indices)],
                          "chosen": None})
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            q = (logits / temperature).softmax(-1)
            if top_k:
                kth = q.topk(top_k).values[-1]
                q = torch.where(q >= kth, q, torch.zeros_like(q))
            if top_p < 1.0:
                sp, si = q.sort(descending=True)
                keep = (sp.cumsum(0) - sp) < top_p
                q = torch.zeros_like(q).scatter(0, si[keep], sp[keep])
            q = q / q.sum()
            nxt = int(torch.multinomial(q, 1, generator=g))
        if record_k:
            steps[-1]["chosen"] = show_token(tok, nxt)
        new.append(nxt)
        if nxt == tok.eos_token_id:
            break
        out = model(torch.tensor([[nxt]], device=model.device), cache=past, use_cache=True)
        past, logits = out.cache, out.logits[0, -1].float()
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    return new, tok.decode(new), seconds, steps


def score_rows(questions, on_text, off_text):
    """把两种模式的抽取结果、对错和 token 数并成表格行。"""
    rows = []
    for k, (q, on, off) in enumerate(zip(questions, on_text, off_text), 1):
        a1, a2 = extract_answer(on["text"]), extract_answer(off["text"])
        rows.append([k, q["answer"], "-" if a1 is None else a1, "✓" if a1 == q["answer"] else "✗",
                     on["tokens"], "-" if a2 is None else a2, "✓" if a2 == q["answer"] else "✗",
                     off["tokens"]])
    return rows
