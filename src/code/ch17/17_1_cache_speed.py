# needs: ch12/12_1_train
"""比较开/关 KV cache 时的生成速度与逐 token 延迟（13M 诗 GPT 与 Qwen3-0.6B）。"""
import statistics
import time

import torch

from common.fmt import table
from common.gpt import load as load_gpt
from common.hf import cache_of, load as load_hf
from common.paths import ckpt
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import device

PROMPT = "床前明月光，疑是地上霜。"
POEM_STEPS = 64
QWEN_STEPS = 512      # 一次跑满 512 步，前 128 / 256 / 512 步直接切片统计
LONG_PROMPT_LEN = 1024
LONG_GEN_STEPS = 64
REPS = 3


def non_embed_params(model, is_hf=False):
    """近似每个 token 前向参与矩阵乘的非嵌入参数量（用于 2N 算力估算）。"""
    seen, total = set(), 0
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = name.lower()
        if is_hf and ("embed" in n or "lm_head" in n):
            continue
        if not is_hf and name.startswith(("tok.", "pos.", "head.")):
            continue
        total += p.numel()
    return total


def make_long_prompt(tok, length, dev):
    """用全唐诗测试集拼出恰好 length 个 token 的长提示。"""
    ids = []
    for p in load_poems("test"):
        ids.extend(tok(p["text"] + "\n", add_special_tokens=False)["input_ids"])
        if len(ids) >= length:
            break
    return torch.tensor([ids[:length]], dtype=torch.long, device=dev)


# ANCHOR: decode_loop
@torch.no_grad()
def run_poem_gpt(model, prompt_ids, steps, use_cache=True):
    """诗 GPT 贪心生成 steps 个字，返回生成 id 列表和每步耗时（ms）。"""
    dev = prompt_ids.device
    ids = prompt_ids
    caches = [dict() for _ in model.blocks] if use_cache else None
    out, step_ms = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        for step in range(steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if use_cache:
                inp = ids if step == 0 else nxt_t
                pos = 0 if step == 0 else caches[0]["k"].shape[2]
                logits, _, _ = model(inp, caches=caches, start=pos)
            else:
                logits, _, _ = model(ids[:, -model.cfg.ctx:])
            nxt = int(logits[0, -1].argmax())
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            out.append(nxt)
            nxt_t = torch.tensor([[nxt]], device=dev)
            if not use_cache:
                ids = torch.cat([ids, nxt_t], dim=1)
    return out, step_ms
# ANCHOR_END: decode_loop


@torch.no_grad()
def run_qwen(model, prompt_ids, steps, use_cache=True):
    """Qwen3 贪心生成 steps 个 token，返回生成 id 列表和每步耗时（ms）。"""
    dev = prompt_ids.device
    ids = prompt_ids
    past = None
    out, step_ms = [], []
    for step in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_cache:
            if step == 0:
                res = model(ids, use_cache=True, logits_to_keep=1)
            else:
                res = model(nxt_t, cache=past, use_cache=True, logits_to_keep=1)
            past = cache_of(res)
        else:
            res = model(ids, use_cache=False, logits_to_keep=1)
        nxt = int(res.logits[0, -1].argmax())
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        out.append(nxt)
        nxt_t = torch.tensor([[nxt]], device=dev)
        if not use_cache:
            ids = torch.cat([ids, nxt_t], dim=1)
    del past, res
    return out, step_ms


def bench(fn, model, prompt_ids, steps, use_cache, reps=REPS):
    """预热一次后跑 reps 遍，返回输出 id、每步延迟中位数列表以及每遍每步记录。"""
    fn(model, prompt_ids, min(steps, 16), use_cache=use_cache)
    runs_ms = []
    out_ids = None
    for _ in range(reps):
        out_ids, ms = fn(model, prompt_ids, steps, use_cache=use_cache)
        runs_ms.append(ms)
    med_steps = [statistics.median(r[i] for r in runs_ms) for i in range(steps)]
    return out_ids, runs_ms, med_steps


def slice_total(runs_ms, k):
    """从多次运行的每步耗时里截取前 k 步，取总耗时的中位数。"""
    return statistics.median(sum(r[:k]) for r in runs_ms)


def token_forwards(P, G, use_cache):
    """从长 P 的提示生成 G 个 token，累计做过前向的 token 总次数。"""
    return (P + G - 1) if use_cache else (G * P + G * (G - 1) // 2)


dev = device()
v = vocab()

# 1. 诗 GPT（第 12 章定稿 base）
poem_model, _ = load_gpt(ckpt("poem_gpt/base.pt"), device=dev)
poem_model.eval()
p_ids = torch.tensor([v.encode(PROMPT)], dtype=torch.long, device=dev)
p_non_emb = non_embed_params(poem_model, is_hf=False)

p_out_on, p_runs_on, p_lat_on = bench(run_poem_gpt, poem_model, p_ids, POEM_STEPS, True)
p_out_off, p_runs_off, p_lat_off = bench(run_poem_gpt, poem_model, p_ids, POEM_STEPS, False)
del poem_model
torch.cuda.empty_cache()

# 2. Qwen3-0.6B：短提示连续生成 512 token + 1024 长提示生成 64 token
tok, qwen = load_hf("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
q_ids = tok(PROMPT, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
q_non_emb = non_embed_params(qwen, is_hf=True)

q_out_on, q_runs_on, q_lat_on = bench(run_qwen, qwen, q_ids, QWEN_STEPS, True)
q_out_off, q_runs_off, q_lat_off = bench(run_qwen, qwen, q_ids, QWEN_STEPS, False)

ql_ids = make_long_prompt(tok, LONG_PROMPT_LEN, dev)
ql_out_on, ql_runs_on, ql_lat_on = bench(run_qwen, qwen, ql_ids, LONG_GEN_STEPS, True)
ql_out_off, ql_runs_off, ql_lat_off = bench(run_qwen, qwen, ql_ids, LONG_GEN_STEPS, False)

cases = [
    ("诗 GPT (64字)", p_ids.shape[1], POEM_STEPS, p_non_emb,
     slice_total(p_runs_on, POEM_STEPS), slice_total(p_runs_off, POEM_STEPS),
     p_lat_on, p_lat_off, sum(a == b for a, b in zip(p_out_on, p_out_off))),
    ("Qwen3 (128)", q_ids.shape[1], 128, q_non_emb,
     slice_total(q_runs_on, 128), slice_total(q_runs_off, 128),
     q_lat_on[:128], q_lat_off[:128], sum(a == b for a, b in zip(q_out_on[:128], q_out_off[:128]))),
    ("Qwen3 (256)", q_ids.shape[1], 256, q_non_emb,
     slice_total(q_runs_on, 256), slice_total(q_runs_off, 256),
     q_lat_on[:256], q_lat_off[:256], sum(a == b for a, b in zip(q_out_on[:256], q_out_off[:256]))),
    ("Qwen3 (512)", q_ids.shape[1], 512, q_non_emb,
     slice_total(q_runs_on, 512), slice_total(q_runs_off, 512),
     q_lat_on, q_lat_off, sum(a == b for a, b in zip(q_out_on, q_out_off))),
    ("Qwen3 (1k+64)", ql_ids.shape[1], LONG_GEN_STEPS, q_non_emb,
     slice_total(ql_runs_on, LONG_GEN_STEPS), slice_total(ql_runs_off, LONG_GEN_STEPS),
     ql_lat_on, ql_lat_off, sum(a == b for a, b in zip(ql_out_on, ql_out_off))),
]

rows, step_rows, bar_on, bar_off = [], [], [], []
for name, P, G, N, ms_on, ms_off, lat_on, lat_off, match in cases:
    tps_on = G / (ms_on / 1000.0)
    tps_off = G / (ms_off / 1000.0)
    bar_on.append(round(tps_on, 1))
    bar_off.append(round(tps_off, 1))
    tf_on = token_forwards(P, G, True)
    tf_off = token_forwards(P, G, False)
    flops_on_g = 2 * N * tf_on / 1e9
    flops_off_g = 2 * N * tf_off / 1e9
    rows.append([
        name,
        f"{ms_on:.0f} / {ms_off:.0f}",
        f"{tps_on:.1f} / {tps_off:.1f}",
        f"{ms_off / ms_on:.2f}x",
        f"{tf_off / tf_on:.1f}x",
        f"{flops_on_g:.1f} / {flops_off_g:.1f}",
        f"{match}/{G}",
    ])
    step_rows.append([
        name,
        f"{lat_on[1]:.2f}", f"{lat_on[-1]:.2f}",
        f"{lat_off[1]:.2f}", f"{lat_off[-1]:.2f}",
        f"{lat_off[-1] / lat_on[-1]:.2f}x",
    ])

print(f"短提示：{PROMPT}（诗 GPT {p_ids.shape[1]} 字，Qwen3 {q_ids.shape[1]} token）；长提示：{LONG_PROMPT_LEN} token；{REPS} 遍中位数")
print(f"非嵌入参数 N：诗 GPT {p_non_emb/1e6:.2f}M，Qwen3-0.6B {q_non_emb/1e6:.1f}M")
print(table(["实验", "总耗时ms(开/关)", "tok/s(开/关)", "实测变慢", "重算倍率", "2N算力GF(开/关)", "逐字一致"],
            rows, align=["l", "r", "r", "r", "r", "r", "r"]))

print("\n单步延迟抽样（ms，第 2 步 vs 末步；第 1 步含提示 prefill）：")
print(table(["实验", "开:第2步", "开:末步", "关:第2步", "关:末步", "末步比"], step_rows))

# 柱状图展示 Qwen3 各长度（诗 GPT 吞吐高出一个数量级，单独在表和正文对照）
qwen_cases = cases[1:]
rec = Rec(__file__)
rec.bar("tokens_per_sec", "Qwen3-0.6B 开/关 KV cache 的生成吞吐",
        [c[0].replace("Qwen3 ", "").strip("()") for c in qwen_cases],
        [{"name": "开 KV cache", "values": bar_on[1:]},
         {"name": "关 KV cache", "values": bar_off[1:]}],
        y={"label": "生成速度（token/s）", "min": 0, "max": 140},
        note=f"本机 bf16 贪心生成，{REPS} 遍中位数；横轴是生成 token 数，1k+64 为 1024 token 提示后续写 64")
rec.curve("latency", "每个生成位置的单步耗时",
          [{"name": "Qwen3 开 cache (512)", "x": list(range(1, QWEN_STEPS + 1)), "y": q_lat_on},
           {"name": "Qwen3 关 cache (512)", "x": list(range(1, QWEN_STEPS + 1)), "y": q_lat_off},
           {"name": "诗 GPT 开 cache (64)", "x": list(range(1, POEM_STEPS + 1)), "y": p_lat_on},
           {"name": "诗 GPT 关 cache (64)", "x": list(range(1, POEM_STEPS + 1)), "y": p_lat_off, "dash": True}],
          x={"label": "生成的第几个 token"},
          y={"label": "单步耗时（ms）", "min": 0},
          marks=[{"x": 119, "label": "第 119 步开始抬头"}],
          note=f"本机一次运行（{REPS} 遍中位数）；第 1 步含提示 prefill，之后每步生成 1 个 token")
rec.save()
