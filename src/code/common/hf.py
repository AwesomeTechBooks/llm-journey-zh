"""真实开源模型（Hugging Face transformers）的几个小工具。模型位置见 common.paths.model_path。"""
import torch

from .paths import model_path


def load(name, dtype=torch.bfloat16, device="cuda", model_cls=None, **kw):
    """加载分词器和模型（eval 模式）。model_cls 默认 AutoModelForCausalLM。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = model_path(name)
    tok = AutoTokenizer.from_pretrained(path)
    cls = model_cls or AutoModelForCausalLM
    # transformers 5.x 的 kernels 功能会在 train()/eval() 时联网下载算子；示例环境断网，关掉
    kw.setdefault("use_kernels", False)
    model = cls.from_pretrained(path, dtype=dtype, **kw)
    if "quantization_config" not in kw and "device_map" not in kw:   # 量化加载（bitsandbytes）时模型已经在 GPU 上，不能再 .to()
        model = model.to(device)
    model = model.eval()
    return tok, model


def chat_prompt(tok, messages, thinking=False, add_generation_prompt=True):
    """按模型自带的对话模板把 messages 渲染成一段文字（Qwen3 的 enable_thinking 控制思考开关）。"""
    kw = {"enable_thinking": thinking} if "enable_thinking" in (tok.chat_template or "") else {}
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt, **kw)


def _byte_decoder():
    """GPT-2 字节级 BPE 的“可见字符 → 字节”表（和 GPT-2 原始实现的 bytes_to_unicode 相同）。
    transformers 5.x 不再导出这个函数，所以这里自己写一份。"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_pieces(tok, text):
    """把文字切成 token，返回 [{"text", "id", "bytes"?}]：半个汉字（字节不完整）时 text 为 "�"，带 bytes。"""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    out = []
    for i in ids:
        piece = tok.decode([i])
        item = {"text": piece, "id": int(i)}
        if "�" in piece:
            # GPT-2/Qwen 的字节级 BPE：token 字符串是把每个字节映射成一个可见字符后的样子，反查回字节
            raw = tok.convert_ids_to_tokens(i)
            inv = _byte_decoder()
            item["bytes"] = " ".join(f"{inv[c]:02x}" for c in raw if c in inv) or raw
        out.append(item)
    return out


@torch.no_grad()
def next_token_table(model, tok, text, k=10, add_special_tokens=False, skip_empty=True):
    """text 之后下一个 token 的前 k 个候选：[(token 文字, 概率)]。
    skip_empty=True 时跳过解码成空白或半个字（含“�”）的 token（概率照原样，不重新归一化）。"""
    ids = tok(text, return_tensors="pt", add_special_tokens=add_special_tokens).input_ids.to(model.device)
    p = model(ids).logits[0, -1].float().softmax(-1)
    top = p.topk(k * 4 if skip_empty else k)
    out = []
    for v, i in zip(top.values, top.indices):
        piece = tok.decode([int(i)])
        if skip_empty and (not piece.strip() or "�" in piece):
            continue
        out.append((piece, float(v)))
        if len(out) == k:
            break
    return out


@torch.no_grad()
def generate_steps(model, tok, text, steps, k=8, greedy=True, temperature=1.0, top_p=None,
                   seed=0, stop_ids=None, add_special_tokens=False):
    """逐个生成，记录每一步概率最高的 k 个候选、它们的 logits 和选中的 token。
    返回（生成的文字, [{"cands": [[文字, 概率]...], "logits": [[文字, logit]...], "chosen": 文字}]）。"""
    g = torch.Generator(device=model.device).manual_seed(seed)
    ids = tok(text, return_tensors="pt", add_special_tokens=add_special_tokens).input_ids.to(model.device)
    out = model(ids, use_cache=True)
    past, logits = _cache_of(out), out.logits[0, -1].float()
    stop_ids = set(stop_ids or [tok.eos_token_id])
    new, rec = [], []
    for _ in range(steps):
        p = logits.softmax(-1)
        top = p.topk(k)
        if greedy:
            nxt = int(logits.argmax())
        else:
            q = (logits / temperature).softmax(-1)
            if top_p:
                sp, si = q.sort(descending=True)
                keep = sp.cumsum(0) - sp < top_p
                q = torch.zeros_like(q).scatter(0, si[keep], sp[keep])
            nxt = int(torch.multinomial(q / q.sum(), 1, generator=g))
        rec.append({"cands": [[tok.decode([int(i)]), float(v)] for v, i in zip(top.values, top.indices)],
                    "logits": [[tok.decode([int(i)]), float(logits[i])] for i in top.indices],
                    "chosen": tok.decode([nxt])})
        new.append(nxt)
        if nxt in stop_ids:
            break
        out = model(torch.tensor([[nxt]], device=model.device), cache=past, use_cache=True)
        past, logits = _cache_of(out), out.logits[0, -1].float()
    return tok.decode(new), rec


@torch.no_grad()
def sequence_logprob(model, tok, prompt, answer):
    """在 prompt 之后接 answer，answer 部分每个 token 的对数概率之和与平均值：(sum, mean, token 数)。"""
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p_ids + a_ids], device=model.device)
    logp = model(ids).logits[0, :-1].float().log_softmax(-1)
    tgt = ids[0, 1:]
    lp = logp.gather(-1, tgt[:, None])[:, 0][len(p_ids) - 1:]
    return float(lp.sum()), float(lp.mean()), len(a_ids)


def choice_scores(model, tok, prompt, choices):
    """多选一：每个候选接在 prompt 后面的 (候选, 对数概率之和, 平均对数概率)。"""
    return [(c, *sequence_logprob(model, tok, prompt, c)[:2]) for c in choices]


@torch.no_grad()
def fill_mask(model, tok, text, k=10):
    """给 AutoModelForMaskedLM 用：text 里每个 [MASK] 位置的前 k 个候选 [[(字, 概率)...], ...]。"""
    enc = tok(text, return_tensors="pt").to(model.device)
    logits = model(**enc).logits[0].float()
    out = []
    for pos in (enc.input_ids[0] == tok.mask_token_id).nonzero()[:, 0].tolist():
        top = logits[pos].softmax(-1).topk(k)
        out.append([(tok.decode([int(i)]).strip(), float(v)) for v, i in zip(top.values, top.indices)])
    return out


def _cache_of(out):
    """transformers 5.x 把 past_key_values 改名为 cache。"""
    c = getattr(out, "cache", None)
    return c if c is not None else out.past_key_values


def params_by_part(model):
    """按部件数参数：嵌入、注意力、前馈（含专家）、归一化、输出层、其他。共用的张量只算一次。"""
    parts, seen = {}, set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = name.lower()
        if "embed" in n or "wte" in n or "wpe" in n:
            key = "嵌入"
        elif "lm_head" in n:
            key = "输出层"
        elif "norm" in n or ".ln" in n or "layernorm" in n:
            key = "归一化"
        elif "attn" in n or "attention" in n:
            key = "注意力"
        elif "mlp" in n or "expert" in n or "router" in n or "gate" in n:
            key = "前馈"
        else:
            key = "其他"
        parts[key] = parts.get(key, 0) + p.numel()
    return parts


cache_of = _cache_of   # 公开的名字：从 transformers 的输出里取 KV cache（5.x 叫 cache，4.x 叫 past_key_values）
