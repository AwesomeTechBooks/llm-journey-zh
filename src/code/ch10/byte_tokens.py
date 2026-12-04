"""字节级分词器的显示和录制：把半个字的 token 写成十六进制字节。

GPT-2/Qwen 的 BPE 词表建在 256 个字节上，一个汉字常常要几个 token 拼出来。
transformers 的 `convert_ids_to_tokens` 返回的是把字节映射成可见字符后的串
（例如 "åº"），直接显示会是乱码；这里换回字节，完整的字照常显示，
不完整的显示成 ‹e5 ba›，并把它记进 tokens 视图的 bytes 字段。

`generate` 和 `common.hf.generate_steps` 做同一件事（贪心、带 KV cache），
只是候选按“字 / 半个字的字节”显示；模型和接口都来自 common。
"""
import re

import torch

# GPT-2 的字节到可见字符映射：可见 ASCII、Latin-1 的大部分直接对应，其余排到 256 以后
_bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
       + list(range(ord("®"), ord("ÿ") + 1)))
_cs = _bs[:]
_n = 0
for _b in range(256):
    if _b not in _bs:
        _bs.append(_b)
        _cs.append(256 + _n)
        _n += 1
BYTE_DECODER = {chr(c): b for b, c in zip(_bs, _cs)}
HEX_TOKEN = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def token_bytes(tok, token_id):
    """token 的原始字节；不是字节级 token（例如 BERT 的 [UNK]、中文整字）时返回 None。"""
    raw = tok.convert_ids_to_tokens(int(token_id))
    if raw is None:
        return None
    if raw in getattr(tok, "all_special_tokens", []):
        return None
    m = HEX_TOKEN.match(raw)
    if m:
        return bytes([int(m.group(1), 16)])
    if raw and all(ch in BYTE_DECODER for ch in raw):
        return bytes(BYTE_DECODER[ch] for ch in raw)
    return None


def show(tok, token_id):
    """返回 (显示文字, 字节十六进制或 None)。完整的字直接显示，半个字显示 ‹e5 ba›。"""
    bs = token_bytes(tok, token_id)
    if bs is None:
        text = tok.decode([int(token_id)])
        text = text.replace("\n", "⏎").replace("\t", "⇥").replace("\r", "␍")
        if text == "":
            text = "∅"
        elif text.strip() == "":
            text = "␣"
        return text, None
    try:
        text = bs.decode("utf-8")
    except UnicodeDecodeError:
        hexed = " ".join(f"{b:02x}" for b in bs)
        return f"‹{hexed}›", hexed
    text = text.replace("\n", "⏎").replace("\t", "⇥").replace("\r", "␍")
    if text == "":
        text = "∅"
    elif text.strip() == "":
        text = "␣"
    return text, None


def pieces(tok, text):
    """把 text 切成 [{"text", "id", "bytes"?}]，给 tokens 视图用。"""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    out = []
    for i in ids:
        shown, hexed = show(tok, i)
        item = {"text": shown, "id": int(i)}
        if hexed:
            item["bytes"] = hexed
        out.append(item)
    return out


def _cache_of(out):
    cache = getattr(out, "cache", None)
    return cache if cache is not None else out.past_key_values


@torch.no_grad()
def generate(model, tok, text, steps, k=6):
    """贪心生成 steps 个 token，候选和选中的 token 都按字/字节显示。"""
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    out = model(ids, use_cache=True)
    cache, logits = _cache_of(out), out.logits[0, -1].float()
    stop = {getattr(tok, "eos_token_id", None)}
    new, rec = [], []
    for _ in range(steps):
        probs = logits.softmax(-1)
        top = probs.topk(k)
        cands = [[show(tok, int(i))[0], float(v)] for v, i in zip(top.values, top.indices)]
        nxt = int(logits.argmax())
        chosen, _ = show(tok, nxt)
        new.append(nxt)
        text_now = tok.decode(new).replace("\n", "⏎")
        tail = text_now if len(text_now) <= 36 else "…" + text_now[-35:]
        rec.append({"cands": cands, "chosen": chosen, "info": "拼出：" + tail})
        if nxt in stop:
            break
        out = model(torch.tensor([[nxt]], device=model.device), cache=cache, use_cache=True)
        cache, logits = _cache_of(out), out.logits[0, -1].float()
    return tok.decode(new), rec, new
