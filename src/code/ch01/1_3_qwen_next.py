# timeout: 300
"""Qwen3-0.6B-Base 对三个前缀的下一个 token：候选分布、分词、对照表。"""
from common.fmt import table
from common.hf import load, next_token_table, token_pieces
from common.rec import Rec

PREFIXES = ["床前明月", "白日依山尽，", "两个黄鹂鸣翠柳，"]
K = 8

def has_han(piece):
    return any("\u4e00" <= ch <= "\u9fff" for ch in piece)

tok, model = load("Qwen3-0.6B-Base")
results = {}
for text in PREFIXES:
    cands = next_token_table(model, tok, text, k=K * 2)
    results[text] = [(piece, p) for piece, p in cands if has_han(piece)][:K]

print("三个前缀被切成哪些 token")
for text in PREFIXES:
    pieces = token_pieces(tok, text)
    desc = "  |  ".join(f"‹{p['bytes']}›" if p.get("bytes") else p["text"] for p in pieces)
    print(f"  {text} → {len(pieces)} 个 token：{desc}")

print("\n下一个 token 的前 5 个候选")
rows = []
for text in PREFIXES:
    rows.append([text] + [f"{piece} {p:.1%}" for piece, p in results[text][:5]])
print(table(["前缀", "第 1", "第 2", "第 3", "第 4", "第 5"], rows))

first = results[PREFIXES[0]]
print(f"\n“{PREFIXES[0]}”的前 3 个：")
for piece, p in first[:3]:
    print(f"  {piece}  {p:.1%}")

rec = Rec(__file__)
rec.bar("next_token", "“床前明月”之后的下一个 token", [piece for piece, _ in first],
        [{"name": "Qwen3-0.6B-Base", "values": [p for _, p in first]}],
        y={"label": "概率", "percent": True, "min": 0}, horizontal=True,
        note="只列含汉字的前 8 个 token，符号 token 略去；概率不重新归一化")
rec.tokens("pieces", "三个前缀被切成哪些 token",
           [{"name": text, "pieces": token_pieces(tok, text)} for text in (PREFIXES[2], PREFIXES[0], PREFIXES[1])],
           note="Qwen3 的分词器；点击色块看 token id")
rec.table("table", "三个前缀的下一个 token",
          ["前缀", "第 1", "第 2", "第 3"],
          [[text] + [f"{piece} {p:.1%}" for piece, p in results[text][:3]] for text in PREFIXES],
          align=["l", "l", "l", "l"],
          note="只列含汉字的前 3 个；概率是模型直接输出的值")
rec.save()
