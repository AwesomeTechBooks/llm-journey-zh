# mode: fail
"""撑爆它：把 300M 诗 GPT 和 64×512 的批塞进 8 GB 显卡，让 OOM 说话。"""
import torch

from budget import clear_cuda, make_gpt, state_bytes
from common.fmt import fmt_bytes
from common.poems import lm_tokens, vocab
from common.train import count_params, device, fmt_count, lm_batches, seed_all

BATCH = 64
CTX = 512
SPEC_300 = dict(d=1024, n_layer=24, n_head=16)

seed_all(0)
dev = device()
v = vocab()
tokens = lm_tokens("train")

clear_cuda()
model = make_gpt(len(v), ctx=CTX, **SPEC_300)
n = count_params(model)
p_b, g_b, o_b = state_bytes(n, "autocast")
free_b, total_b = torch.cuda.mem_get_info()
print(f"模型：300M 诗 GPT（{fmt_count(n)} 参数，24 层，d=1024），批 {BATCH}×{CTX}", flush=True)
print(f"显存预算：总计 {fmt_bytes(total_b)}，当前可用 {fmt_bytes(free_b)}", flush=True)
print(f"静态账（16 B/参数）：参数 {fmt_bytes(p_b)} + 梯度 {fmt_bytes(g_b)} + 优化器 {fmt_bytes(o_b)} = {fmt_bytes(p_b + g_b + o_b)}", flush=True)
print("开始搬上 GPU 并跑一步训练……", flush=True)

model = model.to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
gen = torch.Generator().manual_seed(0)
x, y = lm_batches(tokens, BATCH, CTX, gen, dev)
with torch.autocast("cuda", dtype=torch.bfloat16):
    _, loss, _ = model(x, y)
loss.backward()
opt.step()
