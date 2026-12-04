"""GPT-2 124M 续写英文；同一个模型在中文提示上只能一个字节一个字节地猜。"""
import textwrap

import torch

from common.hf import generate_steps, load, token_pieces
from common.rec import Rec
from common.train import device

PROMPT = "The old library was quiet in the morning, and"
STEPS = 60
ZH = "床前明月"

tok, model = load("gpt2", dtype=torch.float32, device=device())
print(f"gpt2：{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M 参数，"
      f"词表 {len(tok)}")

text, steps = generate_steps(model, tok, PROMPT, STEPS, k=8, greedy=True, seed=0)
print(f"\n英文提示：{PROMPT}")
print("续写（贪心，60 个 token）：")
print(textwrap.fill(text, width=46, subsequent_indent="  "))

pieces = token_pieces(tok, ZH)
print(f"\n中文提示「{ZH}」是 {len(ZH.encode('utf-8'))} 个字节，切成 {len(pieces)} 个 token：")
print("  " + " ".join(p["text"] if "bytes" not in p else f"‹{p['bytes']}›" for p in pieces))
zh_text, _ = generate_steps(model, tok, ZH, 12, k=5, greedy=True, seed=0)
print(f"续写 12 个 token：{zh_text!r}")
print(f"UTF-8 字节：{zh_text.encode('utf-8')!r}")

rec = Rec(__file__)
def vis(t):
    return "␣" if t == " " else "⏎" if t == "\n" else t


rec.gen("gen", "GPT-2 续写英文（贪心，60 个 token）",
        prompt=[w + " " for w in PROMPT.split(" ")],
        steps=[{"cands": [[vis(c), p] for c, p in st["cands"]], "chosen": vis(st["chosen"])} for st in steps],
        note="本机一次运行；贪心解码，前 8 个候选按概率排序")
rec.save()
