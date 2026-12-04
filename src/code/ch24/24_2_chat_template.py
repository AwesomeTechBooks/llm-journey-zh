# timeout: 120
"""用 Qwen3-0.6B 分词器渲染同一段对话的三种形式，统计 token 数与控制 token。"""
from transformers import AutoTokenizer

from common import hf
from common.fmt import table
from common.paths import model_path
from common.rec import Rec

tok = AutoTokenizer.from_pretrained(model_path("Qwen3-0.6B"))
tok_base = AutoTokenizer.from_pretrained(model_path("Qwen3-0.6B-Base"))

# ANCHOR: chat_template
MESSAGES = [
    {"role": "system", "content": "你是一个简洁的中文助手。"},
    {"role": "user", "content": "什么是注意力？"},
]
raw_text = "你是一个简洁的中文助手。\n什么是注意力？\n"
no_think = hf.chat_prompt(tok, MESSAGES, thinking=False)
with_think = hf.chat_prompt(tok, MESSAGES, thinking=True)
# ANCHOR_END: chat_template

added_ids = set(tok.added_tokens_decoder.keys())
special_ids = set(tok.all_special_ids)

VARIANTS = [
    ("Base 裸文本", raw_text),
    ("Instruct（思考）", with_think),
    ("Instruct（非思考）", no_think),
]

rows, samples = [], []
for name, text in VARIANTS:
    pieces = hf.token_pieces(tok, text)
    n_tot = len(pieces)
    ctrl = [p["text"] for p in pieces if p["id"] in added_ids]
    n_sp = sum(1 for p in pieces if p["id"] in special_ids)
    # 把换行替换成可见符号 ⏎，方便在页面上看到每个换行 token 且不打断 HTML
    vis_pieces = [{**p, "text": p["text"].replace("\n", "⏎")} for p in pieces]
    rows.append([name, n_tot, n_sp, len(ctrl), " ".join(ctrl) if ctrl else "（无）"])
    samples.append({"name": name, "pieces": vis_pieces})

print(f"Base eos_token:     {tok_base.eos_token} (id={tok_base.eos_token_id})")
print(f"Instruct eos_token: {tok.eos_token} (id={tok.eos_token_id})\n")
print(table(["模板", "总 token", "特殊 token", "控制 token", "出现的控制 token"], rows,
            align=["l", "r", "r", "r", "l"]))

print("\n关键控制 token 的编号：")
ctrl_rows = []
for token_str in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]:
    tid = tok.convert_tokens_to_ids(token_str)
    ctrl_rows.append([token_str, tid, "是" if tid in special_ids else "否（added）"])
print(table(["token", "id", "在 all_special_ids 中"], ctrl_rows, align=["l", "r", "l"]))

print("\n三种渲染后的原文（⏎ 表示换行）：")
for name, text in VARIANTS:
    print(f"[{name}] {text.replace(chr(10), '⏎')}")

rec = Rec(__file__)
rec.tokens("templates", "同一段对话在三种模板下的 token 序列", samples,
           note="Qwen3-0.6B 分词器；非思考模式预填了空的 <think>⏎⏎</think>⏎⏎（⏎ 表示换行）")
rec.save()
