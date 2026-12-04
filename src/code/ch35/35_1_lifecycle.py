# needs: ch12/12_1_train
# needs: ch24/24_4_poem_sft
# needs: ch26/26_3_dpo
# needs: ch27/27_2_grpo
# timeout: 600
"""35.1 同一句上句，五个版本各写 24 字；GRPO 版做 per-channel / per-tensor int8，
再用 Qwen3-0.6B 量一次 int8 的两种 scale 粒度（13M 模型看不出差别，换成另一个模型）。"""
import gc
import statistics

import torch
import torch.nn as nn

from ch30.quant import quantize_sym
from common import hf
from common.fmt import table
from common.gpt import load
from common.paths import ckpt
from common.poems import lm_text, vocab
from common.rec import Rec
from common.train import Timer, seed_all

STEPS = 24
PROMPTS = [("五言", "白日依山尽，"), ("七言", "两个黄鹂鸣翠柳，"), ("题目", "题：山中；诗：")]
STAGES = [("base", "base.pt"), ("SFT", "sft.pt"), ("DPO", "dpo.pt"), ("GRPO", "grpo.pt")]
Q3_PROMPT = "床前明月光，"
Q3_CHUNKS, Q3_LEN = 4, 256


def generate(model, v, prompt, steps=STEPS, record=0, stop=True):
    ids = torch.tensor([v.encode(prompt)], device=next(model.parameters()).device)
    out, rec = model.generate(ids, steps, greedy=True, stop=v.eos if stop else None, record=record)
    return v.decode(out), rec


def per_char_ms(model, v, prompt, reps=3):
    """同一句上句固定生成 24 步（不提前停），重复 3 次取中位数，除以 24。"""
    generate(model, v, prompt, stop=False)           # 预热
    times = []
    for _ in range(reps):
        with Timer() as t:
            generate(model, v, prompt, stop=False)
        times.append(t.seconds / STEPS)
    return statistics.median(times) * 1000


def embed_weight(model):
    """词嵌入的权重（诗 GPT 叫 tok，HF 模型用 get_input_embeddings）。"""
    return model.tok.weight if hasattr(model, "tok") else model.get_input_embeddings().weight


def weight_mb(model, quant=False, granularity="channel"):
    """部署时的权重大小（按 1024² 折算 MB）：bf16 每参数 2 字节；int8 线性层每参数 1 字节，
    按通道时每个输出通道一个 fp32 scale，整张量时每个矩阵一个。
    和词嵌入共享的输出层不量化（量化它就把共享的表拆开了）。"""
    tied = embed_weight(model)
    linears = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear) and m.weight is not tied}
    total = scales = 0
    for p in model.parameters():
        if quant and id(p) in linears:
            total += p.numel()
            scales += p.shape[0] * 4 if granularity == "channel" else 4
        else:
            total += p.numel() * 2
    return (total + scales) / 1024**2


def quantize(model, granularity):
    """权重量化成 int8 再反量化回 bf16（模拟量化）：返回（层数，相对权重误差）。"""
    tied = embed_weight(model)
    n, num, den = 0, 0.0, 0.0
    for m in model.modules():
        if not isinstance(m, nn.Linear) or m.weight is tied:
            continue
        w = m.weight.data.float()
        wq = quantize_sym(w, 8, granularity, axis=-1)
        num += float((wq - w).pow(2).sum())
        den += float(w.pow(2).sum())
        m.weight.data = wq.to(m.weight.dtype)
        n += 1
    return n, (num / den) ** 0.5


seed_all(0)
v, dev = vocab(), "cuda" if torch.cuda.is_available() else "cpu"
stages, rows = [], []
for label, fname in STAGES:
    model, _ = load(ckpt("poem_gpt/" + fname), device=dev)
    n_param = sum(p.numel() for p in model.parameters())
    ms_list = [per_char_ms(model, v, prompt) for _, prompt in PROMPTS]
    outs = [generate(model, v, prompt)[0] for _, prompt in PROMPTS]
    stages.append((label, model, n_param, weight_mb(model), ms_list, outs))

print(f"四个检查点：{stages[0][2]:,} 参数（6 层、d=384，第 12 章）；生成 24 字，贪心")
for label, _, _, size, ms_list, outs in stages:
    for (pname, _), ms, text in zip(PROMPTS, ms_list, outs):
        rows.append([label, pname, f"{size:.1f}", f"{ms:.2f}", text])

# GRPO 的两种 int8 scale 粒度：per-channel 和 per-tensor
quant_rows, sizes, summary = [], [(label, round(size, 1)) for label, _, _, size, _, _ in stages], []
for gran, label in [("channel", "GRPO int8-通道"), ("tensor", "GRPO int8-整张")]:
    model, _ = load(ckpt("poem_gpt/grpo.pt"), device=dev)
    nq, err = quantize(model, gran)
    ms_list = [per_char_ms(model, v, prompt) for _, prompt in PROMPTS]
    size = weight_mb(model, quant=True, granularity=gran)
    outs = [generate(model, v, prompt)[0] for _, prompt in PROMPTS]
    for (pname, _), ms, text in zip(PROMPTS, ms_list, outs):
        quant_rows.append([label, pname, f"{size:.1f}", f"{ms:.2f}", text])
    sizes.append((label, round(size, 1)))
    summary.append(f"{label}：{nq} 个线性层，权重相对误差 {100 * err:.1f}%，{size:.1f} MB")
    del model
    gc.collect()
    torch.cuda.empty_cache()

all_rows = rows + quant_rows
print(table(["版本", "提示", "权重/MB", "每字/ms", "生成（≤24 字）"], all_rows,
            align=["l", "c", "r", "r", "l"]))
print("\n".join(summary))
rec = Rec(__file__)
rec.table("stages", "同一套 13M 参数：四个检查点和两种 int8，各写 24 字",
          ["版本", "提示", "权重/MB", "每字/ms", "生成（≤24 字）"], all_rows,
          align=["l", "c", "r", "r", "l"],
          note="前四组是流水线上的四个检查点，后两组是 GRPO 的 int8 模拟（反量化回 bf16 再乘）")
rec.bar("size", "四个检查点和两种 int8 的权重占多少", [s[0] for s in sizes],
        [{"name": "权重", "values": [s[1] for s in sizes]}],
        y={"label": "MB", "min": 0},
        note="按部署格式算：bf16 2 字节/参数；仅线性层 int8（1 字节/参数 + scale），词嵌入和归一化保留 bf16")

# 逐字回放：GRPO 版按题目《山中》写一首五绝
grpo = stages[-1][1]
text, rec_steps = generate(grpo, v, PROMPTS[2][1], record=5)
prompt_chars = list(PROMPTS[2][1]) + ["→"]
steps = []
for s in rec_steps:
    cands = [[v.itos[i], p] for i, p in zip(s["ids"], s["probs"])
             if v.itos[i] not in ("<pad>", "<bos>", "<eos>", "<unk>")]
    steps.append({"cands": cands[:5], "chosen": v.itos[s["chosen"]]})
rec.gen("gen", "GRPO 版按题目《山中》逐字写诗", prompt_chars, steps,
        note="贪心，最多 24 字；候选概率是 softmax 后的原值")

for _, model, *_ in stages:
    del model
gc.collect()
torch.cuda.empty_cache()

# Qwen3-0.6B：另一个模型、另一套词表；13M 的诗 GPT 在两种 scale 下都还通顺
tok, _ = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
ids = tok(lm_text("test"), return_tensors="pt", add_special_tokens=False).input_ids[0]
chunks = [ids[i * Q3_LEN:(i + 1) * Q3_LEN][None].to(dev) for i in range(Q3_CHUNKS)]


@torch.no_grad()
def qwen_ce(model):
    return sum(float(model(c, labels=c).loss) for c in chunks) / len(chunks)


def qwen_run(mode):
    _, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
    err = 0.0
    if mode != "bf16":
        _, err = quantize(model, mode)
    ce = qwen_ce(model)
    hf.generate_steps(model, tok, Q3_PROMPT, steps=4, k=5, greedy=True)   # 预热，免得第一次计时把 kernel 选择算进去
    with Timer() as t:
        text, _ = hf.generate_steps(model, tok, Q3_PROMPT, steps=24, k=5, greedy=True)
    ms = 1000 * t.seconds / 24
    size = weight_mb(model, quant=mode != "bf16", granularity=mode)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    shown = {"bf16": "bf16", "channel": "通道", "tensor": "整张"}[mode]
    return [shown, f"{size:.1f}", "—" if mode == "bf16" else f"{100 * err:.1f}%",
            f"{ce:.4f}", f"{ms:.2f}", (Q3_PROMPT + text).strip()]


print("\nQwen3-0.6B（另一个模型，第 30 章 30.2 节的 quantize_sym 仅权重 int8）：")
qrows = [qwen_run("bf16"), qwen_run("channel"), qwen_run("tensor")]
print(table(["设置", "MB", "误差", "CE", "ms", "生成（24 token）"], qrows,
            align=["l", "r", "r", "r", "r", "l"]))
print(f"测试 CE：{Q3_CHUNKS} 段 × {Q3_LEN} token（唐诗测试集），CE 越低越好")
rec.table("qwen", "Qwen3-0.6B 的 int8：按通道与整张量",
          ["设置", "MB", "误差", "CE", "ms", "生成（24 token）"], qrows,
          align=["l", "r", "r", "r", "r", "l"],
          note="CE 在 4 段 256 token 的唐诗测试集上算；ms 是每 token 耗时；生成是贪心，24 token")
rec.save()
