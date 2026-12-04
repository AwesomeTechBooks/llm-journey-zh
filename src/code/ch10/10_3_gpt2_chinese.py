# timeout: 300
"""GPT-2 续写中文：提示被切成字节 token，输出也是一个 token 一个 token 猜出来的。"""
import torch

from byte_tokens import generate, pieces
from common import hf
from common.rec import Rec
from common.train import device

PROMPT = "床前明月光，疑是地上霜。"
UNSEEN = "今天天气很好，我们一起去公园散步。"

dev = device()
tok, model = hf.load("gpt2", dtype=torch.float32, device=dev)
prompt_pieces = pieces(tok, PROMPT)
out1, steps1, ids1 = generate(model, tok, PROMPT, 40, k=6)
out2, steps2, ids2 = generate(model, tok, UNSEEN, 30, k=6)

n_half = sum(1 for p in prompt_pieces if "bytes" in p)
print(f"提示 {len(PROMPT)} 个字符 → {len(prompt_pieces)} 个 token，其中 {n_half} 个是半个字")
print(f"续写 {len(ids1)} 个 token：{out1!r}")
print(f"现代汉语提示 {len(UNSEEN)} 个字符 → {len(pieces(tok, UNSEEN))} 个 token")
print(f"续写 {len(ids2)} 个 token：{out2!r}")
print("前 8 个 token：" + " ".join(p["text"] for p in prompt_pieces[:8]))

rec = Rec(__file__)
rec.tokens("tokens", "GPT-2 看到的两个提示",
           [{"name": "《静夜思》提示", "pieces": prompt_pieces},
            {"name": "现代汉语提示", "pieces": pieces(tok, UNSEEN)}],
           note="两个提示；黄色的是半个字（字节），点击或悬停看十六进制")
rec.gen("gen", "《静夜思》提示：逐 token 续写", prompt=list(PROMPT), steps=steps1,
        note="‹…› 是一个 token 的字节；图下方的“拼出”是已经解码的中文")
rec.gen("gen_unseen", "现代汉语提示：逐 token 续写", prompt=list(UNSEEN), steps=steps2,
        note="同样是字节 token；这次拼出重复的无意义汉字，末尾还有一个残字节")
rec.save()
