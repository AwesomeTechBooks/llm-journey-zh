# timeout: 300
"""Qwen3、GPT-2、BERT 三个分词器切同样的文字，并统计 100 首诗的 token 数。"""
from transformers import AutoConfig, AutoTokenizer

from byte_tokens import pieces
from common.fmt import table
from common.paths import model_path
from common.poems import load_poems, sample
from common.rec import Rec

NAMES = ["Qwen3-0.6B", "gpt2", "bert-base-chinese"]
SHORT = {"Qwen3-0.6B": "Qwen3", "gpt2": "GPT-2", "bert-base-chinese": "BERT"}
TEXTS = [("中文", "床前明月光，疑是地上霜。"),
         ("英文", "The quick brown fox jumps over the lazy dog."),
         ("数字", "1234567890 9876543210 3.14159265358979"),
         ("emoji", "🙂🚀❤️🌏")]
# 上下文窗口按模型说明：Qwen3-0.6B 训练时 32,768 个 token，GPT-2 1,024，BERT 512
CTX = {"Qwen3-0.6B": 32768, "gpt2": 1024, "bert-base-chinese": 512}

tok, cfg = {}, {}
for name in NAMES:
    tok[name] = AutoTokenizer.from_pretrained(model_path(name))
    cfg[name] = AutoConfig.from_pretrained(model_path(name))


def n_tokens(text):
    return {name: len(tok[name](text, add_special_tokens=False)["input_ids"]) for name in NAMES}


picks = sample(load_poems("test"), 100, seed=7)
texts = [p["text"] for p in picks]
n_chars = sum(len(t) for t in texts)
total = {name: sum(len(tok[name](t, add_special_tokens=False)["input_ids"]) for t in texts)
         for name in NAMES}
tpc = {name: total[name] / n_chars for name in NAMES}
qwen = total["Qwen3-0.6B"]


def cache_bytes(name):
    """每个 token 每层的 KV cache 字节数，以及 100 万字整段放进上下文时的总量。"""
    if name == "bert-base-chinese":
        return None, None                # 编码器，不做自回归生成，没有 KV cache
    c = cfg[name]
    if name == "gpt2":
        d, layers, heads = c.n_embd, c.n_layer, c.n_head
        kv_heads = heads
    else:
        d, layers, heads = c.hidden_size, c.num_hidden_layers, c.num_attention_heads
        kv_heads = getattr(c, "num_key_value_heads", heads)
    head_dim = getattr(c, "head_dim", d // heads)   # Qwen3 的 head_dim 和 hidden/heads 不同
    per_token = 4 * kv_heads * head_dim * layers
    return per_token, per_token * 1_000_000 * tpc[name]


rows = []
for name in NAMES:
    per_token, kv = cache_bytes(name)
    rows.append([SHORT[name], f"{cfg[name].vocab_size:,}", f"{total[name]:,}", f"{tpc[name]:.3f}",
                 f"{total[name] / qwen:.2f}", f"{CTX[name]:,}", f"{int(CTX[name] / tpc[name]):,}",
                 f"{per_token:,}" if per_token else "—", f"{kv / 1e9:.2f} GB" if kv else "—"])

print("100 首测试诗，共 %s 字" % f"{n_chars:,}")
print(table(["分词器", "嵌入行", "token 数", "token/字", "相对成本", "上下文", "能装字", "每 token 字节", "百万字 KV"], rows))
print("每百万字 token：" + " / ".join(f"{SHORT[n]} {int(1_000_000 * tpc[n])}" for n in NAMES))
print("GPT-2 的基础字节词表：256 个")
print("Qwen3 分词器 id 数：%s；config vocab_size：%s" % (f"{len(tok['Qwen3-0.6B']):,}", f"{cfg['Qwen3-0.6B'].vocab_size:,}"))
print("同一句中文：" + " / ".join(f"{SHORT[n]} {len(pieces(tok[n], TEXTS[0][1]))}" for n in NAMES) + " 个 token")
print("四段文字的 token 数（Qwen3 / GPT-2 / BERT）：")
for label, text in TEXTS:
    counts = n_tokens(text)
    print(f"  {label:5s} " + " / ".join(str(counts[n]) for n in NAMES) + f"   {text}")

rec = Rec(__file__)
rec.tokens("opening", "同一句诗，三个分词器",
           [{"name": SHORT[n], "pieces": pieces(tok[n], TEXTS[0][1])} for n in NAMES],
           note="切到 GPT-2 看黄色半字；点击或悬停看十六进制")
by_label = dict(TEXTS)
order = [("英文", "bert-base-chinese")] + [(label, n) for label, text in TEXTS for n in NAMES
                                            if not (label == "英文" and n == "bert-base-chinese")]
rec.tokens("tokens", "四段文字，三个分词器",
           [{"name": f"{SHORT[n]}·{label}", "pieces": pieces(tok[n], by_label[label])}
            for label, n in order],
           note="按钮切换文字和分词器；BERT 的 [UNK] 是词表里没有的字")
rec.table("table", "100 首诗的 token 数和相对成本",
          ["分词器", "token 数", "token/字", "成本"],
          [[r[0], r[2], r[3], r[4]] for r in rows],
          align=["l", "r", "r", "r"],
          note=f"100 首测试诗，共 {n_chars:,} 字；成本以 Qwen3 为 1")
rec.save()
