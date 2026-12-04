# timeout: 420
"""Qwen3-0.6B 开/关思考做 30 道自己生成的算术题，比较准确率、token 数和时间。"""
import torch

from common.fmt import pct, table
from common.hf import chat_prompt, load
from common.rec import Rec
from common.train import Timer, seed_all
from reason import extract_answer, generate, make_questions, score_rows

N = 30
MAX_THINK = 1000
MAX_DIRECT = 100
RECORD_STEPS = 80

seed_all(0)
tok, model = load("Qwen3-0.6B")
questions = make_questions(N, seed=7)


# ANCHOR: run
def run(thinking, max_new):
    # Qwen3 官方建议：思考 T=0.6/top-p 0.95/top-k 20，非思考 T=0.7/top-p 0.8/top-k 20
    kw = (dict(temperature=0.6, top_p=0.95, top_k=20) if thinking
          else dict(temperature=0.7, top_p=0.8, top_k=20))
    rows = []
    with Timer() as t:
        for k, q in enumerate(questions):
            prompt = chat_prompt(tok, [{"role": "user", "content":
                                        q["q"] + " 请计算，最后把答案写在 \\boxed{} 里。"}],
                                 thinking=thinking)
            new, text, sec, _ = generate(model, tok, prompt, max_new=max_new,
                                         seed=(1000 if thinking else 2000) + k, **kw)
            rows.append({"text": text, "tokens": len(new), "seconds": sec,
                         "closed": "</think>" in text})
    return rows, t.seconds
# ANCHOR_END: run


print(f"Qwen3-0.6B，{N} 道自己生成的算术/应用题；思考最多 {MAX_THINK} token，"
      f"直接回答最多 {MAX_DIRECT} token；按 Qwen3 官方推荐参数采样（固定种子）")
on, on_sec = run(True, MAX_THINK)
off, off_sec = run(False, MAX_DIRECT)

acc_on = sum(extract_answer(r["text"]) == q["answer"] for q, r in zip(questions, on)) / N
acc_off = sum(extract_answer(r["text"]) == q["answer"] for q, r in zip(questions, off)) / N
cov_on = sum(extract_answer(r["text"]) is not None for r in on) / N
cov_off = sum(extract_answer(r["text"]) is not None for r in off) / N
avg = lambda rows, k: sum(r[k] for r in rows) / len(rows)

print()
rows = score_rows(questions, on, off)
print(table(["#", "标准", "思考答案", "对", "tok", "直接答案", "对", "tok"], rows,
            align=["r", "r", "r", "c", "r", "r", "c", "r"]))
print()
closed = sum(r["closed"] for r in on)
print(f"思考模式写出 </think> 的题数：{closed}/{N}")
print(table(["模式", "准确率", "抽到答案", "平均 token", "平均耗时(s)", "合计(s)"],
            [["思考开", pct(acc_on), pct(cov_on), f"{avg(on, 'tokens'):.1f}",
              f"{avg(on, 'seconds'):.2f}", f"{on_sec:.1f}"],
             ["思考关", pct(acc_off), pct(cov_off), f"{avg(off, 'tokens'):.1f}",
              f"{avg(off, 'seconds'):.2f}", f"{off_sec:.1f}"]],
            align=["l", "r", "r", "r", "r", "r"]))

k = next(i for i, q in enumerate(questions) if q["kind"] == "加")
q = questions[k]
prompt = chat_prompt(tok, [{"role": "user", "content":
                            q["q"] + " 请计算，最后把答案写在 \\boxed{} 里。"}],
                     thinking=True)
_, text, _, steps = generate(model, tok, prompt, max_new=MAX_THINK,
                             record_k=8, record_steps=RECORD_STEPS,
                             temperature=0.6, top_p=0.95, top_k=20, seed=1000 + k)
for st in steps:
    st["chosen"] = st["chosen"].replace("\r", "⏎")
    st["cands"] = [[c.replace("\r", "⏎"), p] for c, p in st["cands"]]
print(f"\n思考前缀（题：{q['q']}，前 {RECORD_STEPS} 步）：")
print("  " + text[:120].replace("\n", " / "))

rec = Rec(__file__)
rec.bar("accuracy", "开/关思考在 30 道算术题上的准确率",
        ["思考开", "思考关"],
        [{"name": "准确率", "values": [acc_on, acc_off]}],
        y={"label": "准确率", "percent": True, "min": 0, "max": 1},
        note="Qwen3-0.6B 官方采样参数、固定种子；思考最多 1000 token，直接回答最多 100 token")
rec.table("tokens", "30 道题的答案与生成长度",
          ["题号", "题型", "标准答案", "思考答案", "思考 token", "思考写完", "直接答案", "直接 token"],
          [[i, q["kind"], q["answer"], str(extract_answer(r1["text"])), r1["tokens"],
            "是" if r1["closed"] else "否", str(extract_answer(r2["text"])), r2["tokens"]]
           for i, (q, r1, r2) in enumerate(zip(questions, on, off), 1)],
          align=["r", "l", "r", "r", "r", "c", "r", "r"],
          note="答案抽取：先找 \\boxed{}，没有就取最后一个阿拉伯数字")
rec.gen("thinking", f"思考模式的前 {RECORD_STEPS} 个 token",
        prompt=["题："] + list(q["q"]) + ["→"], steps=steps,
        note="Qwen3-0.6B，思考模式 T=0.6/top-p 0.95/top-k 20；每步显示概率最高的 8 个候选")
rec.save()
