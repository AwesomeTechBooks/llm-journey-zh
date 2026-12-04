"""全量微调 Qwen3-0.6B 要多少显存：先算四项账，再在 8 GB 上实测一步。"""
import torch

from budget import clear_cuda, state_bytes
from common.fmt import fmt_bytes, table
from common.hf import load as hf_load, params_by_part
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all

BATCH = 1
CTX = 256
GB = 1024 ** 3

seed_all(0)
dev = device()


# ANCHOR: qwen_step
def try_qwen_step(dtype, use_autocast):
    """加载 Qwen3-0.6B，尝试跑两步（让优化器状态与激活同时在场），记录阶段与峰值显存。"""
    clear_cuda()
    stage = "init"
    n = vocab_size = 0
    parts = None
    model = opt = out = loss = ids = None
    try:
        tok, model = hf_load("Qwen3-0.6B", dtype=dtype, device=dev, use_kernels=False)
        model.train()
        n = count_params(model)
        vocab_size = model.config.vocab_size
        parts = params_by_part(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
        ids = torch.randint(0, tok.vocab_size, (BATCH, CTX), device=dev)
        for step in (1, 2):
            stage = f"step{step}_fwd"
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                out = model(ids, labels=ids, use_cache=False)
                loss = out.loss
            stage = f"step{step}_bwd"
            opt.zero_grad(set_to_none=True)
            loss.backward()
            del out, loss
            out = loss = None
            stage = f"step{step}_opt"
            opt.step()
        stage = "完成(2步)"
        peak = torch.cuda.max_memory_allocated()
        err_msg = None
    except torch.OutOfMemoryError as e:
        peak = torch.cuda.max_memory_allocated()
        stage = f"OOM@{stage}"
        err_msg = str(e).splitlines()[0].split(" Including")[0]
    finally:
        del model, opt, out, loss, ids
        clear_cuda()
    return n, vocab_size, parts, stage, peak, err_msg
# ANCHOR_END: qwen_step


# 先按 bf16 读参数量并测纯 bf16，再测标准 autocast（fp32 权重）
n_bf, vocab_size, parts, st_bf, peak_bf, err_bf = try_qwen_step(torch.bfloat16, use_autocast=False)
_, _, _, st_ac, peak_ac, err_ac = try_qwen_step(torch.float32, use_autocast=True)
n = n_bf

print(f"Qwen3-0.6B 总参数：{n:,}（{fmt_count(n)}），词表大小：{vocab_size:,}")
print("参数构成：" + "，".join(f"{k} {fmt_count(v)}" for k, v in parts.items()))

# 三种写法的理论静态账 + 实测结果
rows = []
for label, mode, measured_st, measured_peak in [
    ("autocast（fp32 权重 + fp32 Adam，16B）", "autocast", st_ac, peak_ac),
    ("bf16 权重 + fp32 Adam（无主副本，12B）", "no_master", "未单测（估算）", None),
    ("纯 bf16（bf16 权重 + bf16 Adam，8B）", "pure_bf16", st_bf, peak_bf),
]:
    p_b, g_b, o_b = state_bytes(n, mode)
    tot = p_b + g_b + o_b
    rows.append([
        label,
        f"{p_b / GB:.2f} GB",
        f"{g_b / GB:.2f} GB",
        f"{o_b / GB:.2f} GB",
        f"{tot / GB:.2f} GB",
        measured_st,
        f"{measured_peak / GB:.2f} GB" if measured_peak is not None else "—",
    ])

header = ["方案", "参数", "梯度", "优化器", "静态合计", "批 1×256 结果", "实测峰值"]
print(table(header, rows))
if err_ac:
    print(f"autocast 报错：{err_ac}")
if err_bf:
    print(f"纯 bf16 报错：{err_bf}")

rec = Rec(__file__)
rec.table(
    "estimate",
    "Qwen3-0.6B 全量微调的显存估算与实测",
    header,
    rows,
    align=["l", "r", "r", "r", "r", "l", "r"],
    note=f"总参数 {fmt_count(n)}；批 {BATCH}×{CTX} 跑 2 步 fwd+bwd+step（不含激活重算，本机一次运行）",
)
rec.save()
