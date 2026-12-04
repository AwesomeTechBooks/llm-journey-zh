# timeout: 300
"""比较 Qwen3-0.6B-Base（裸文本）与 Qwen3-0.6B（非思考对话模板）在 6 个提示上的行为差异。"""
import gc
import torch

from common import hf
from common.fmt import table
from common.rec import Rec
from common.train import Timer, device

MAX_NEW = 60
PROMPTS = [
    ("续写", "床前明月光，"),
    ("续写", "深度学习里的注意力机制可以"),
    ("解释", "什么是注意力？"),
    ("解释", "为什么预训练模型需要微调？"),
    ("写诗", "请以“秋江”为题写一首五言绝句。"),
    ("写诗", "请以“春夜”为题写一首七言绝句。"),
]


def clean_preview(text, limit=36):
    s = text.replace("\n", "⏎").strip()
    return s if len(s) <= limit else s[:limit] + "…"


def run_model(name, use_chat):
    dev = device()
    tok, model = hf.load(name, dtype=torch.bfloat16, device=dev)
    stop_ids = [tok.eos_token_id]
    results, answer_rec = [], None
    with Timer() as t:
        for cat, prompt in PROMPTS:
            if use_chat:
                inp = hf.chat_prompt(tok, [{"role": "user", "content": prompt}], thinking=False)
            else:
                inp = prompt
            text, steps = hf.generate_steps(model, tok, inp, steps=MAX_NEW, k=8, greedy=True,
                                            stop_ids=stop_ids)
            hit_eos = bool(steps and steps[-1]["chosen"] == tok.eos_token)
            # 用完整生成的字符串去掉结尾 eos，避免拆成单字节 token 时出现乱码占位符
            shown_steps = steps[:-1] if hit_eos else steps
            clean_text = text[:-len(tok.eos_token)] if hit_eos and text.endswith(tok.eos_token) else text
            results.append({
                "cat": cat, "prompt": prompt, "n_tok": len(shown_steps),
                "hit_eos": hit_eos, "text": clean_text,
            })
            if use_chat and prompt == "什么是注意力？":
                vis = lambda t: t.replace("\n", "⏎")
                answer_rec = [{"cands": [[vis(c), pr] for c, pr in s["cands"]],
                               "chosen": vis(s["chosen"])} for s in shown_steps]
    eos_tok = tok.eos_token
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results, answer_rec, eos_tok, t.seconds


base_res, _, base_eos, base_sec = run_model("Qwen3-0.6B-Base", use_chat=False)
inst_res, inst_answer, inst_eos, inst_sec = run_model("Qwen3-0.6B", use_chat=True)

print(f"Qwen3-0.6B-Base（eos={base_eos}，裸文本）耗时 {base_sec:.1f} 秒")
print(f"Qwen3-0.6B     （eos={inst_eos}，非思考模板）耗时 {inst_sec:.1f} 秒")
print(f"每条提示贪心生成上限 {MAX_NEW} token（⏎ 表示换行）\n")

rows = []
for b, ins in zip(base_res, inst_res):
    rows.append([b["cat"], b["prompt"], "Base", b["n_tok"], "是" if b["hit_eos"] else "否",
                 clean_preview(b["text"])])
    rows.append([ins["cat"], ins["prompt"], "Instruct", ins["n_tok"], "是" if ins["hit_eos"] else "否",
                 clean_preview(ins["text"])])

print(table(["类别", "提示", "模型", "token", "命中eos", "前 36 字"], rows,
            align=["l", "l", "l", "r", "r", "l"]))

print("\n写诗提示的完整生成（去掉结尾 eos，⏎ 表示换行）：")
for tag, res in [("Base", base_res), ("Instruct", inst_res)]:
    for r in res:
        if r["cat"] == "写诗":
            print(f"  {tag} · {r['prompt']}")
            print(f"    {r['text'].replace(chr(10), '⏎')}")

base_eos_n = sum(r["hit_eos"] for r in base_res)
inst_eos_n = sum(r["hit_eos"] for r in inst_res)
base_avg = sum(r["n_tok"] for r in base_res) / len(base_res)
inst_avg = sum(r["n_tok"] for r in inst_res) / len(inst_res)
print(f"\n汇总：Base 命中 eos {base_eos_n}/6（平均 {base_avg:.1f} token），"
      f"Instruct 命中 eos {inst_eos_n}/6（平均 {inst_avg:.1f} token）")


def cell(r):
    stop = "是" if r["hit_eos"] else "否"
    return f"{r['n_tok']} / {stop} · {clean_preview(r['text'])}"

summary_rows = []
for b, ins in zip(base_res, inst_res):
    for tag, r in [("Base", b), ("Instruct", ins)]:
        summary_rows.append([f"{r['prompt']} · {tag}", cell(r)])
rec = Rec(__file__)
rec.table("summary", "Base 与 Instruct 在 6 个提示上的贪心生成",
          ["提示 · 模型", "token / 结束 · 生成内容（前 36 字）"], summary_rows,
          align=["l", "l"],
          note="Base 裸文本、Instruct 非思考模板，均贪心生成最多 60 token；"
               "每格为 token 数 / 命中结束符 · 前 36 字，⏎ 表示换行")
rec.gen("answer", "Qwen3-0.6B 回答“什么是注意力？”",
        prompt=["什么是注意力？", "→"], steps=inst_answer,
        note="非思考对话模板，贪心生成，每步显示概率最高的 8 个候选；⏎ 表示换行")
rec.save()
