"""混合精度与激活重算：28M 模型比 fp32 vs bf16、以及无重算 vs 激活重算。"""
import torch

from budget import SIZES, clear_cuda, make_gpt
from common.fmt import fmt_bytes, table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import Timer, count_params, device, fmt_count, lm_batches, seed_all

STEPS = 20          # 每组正式计 20 步
WARMUP = 2
SPEC = dict(SIZES)["28M"]

seed_all(0)
dev = device()
v = vocab()
tokens = lm_tokens("train")


# ANCHOR: run_case
def run_case(batch, ctx, amp, ckpt, amp_cache=True):
    clear_cuda()
    seed_all(0)
    model = opt = x = y = loss = None
    final_loss = None
    try:
        model = make_gpt(len(v), ctx=ctx, grad_checkpoint=ckpt, **SPEC).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=True)
        gen = torch.Generator().manual_seed(0)
        for _ in range(WARMUP):
            x, y = lm_batches(tokens, batch, ctx, gen, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp, cache_enabled=amp_cache):
                _, loss, _ = model(x, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.reset_peak_memory_stats()
        with Timer() as t:
            for _ in range(STEPS):
                x, y = lm_batches(tokens, batch, ctx, gen, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp, cache_enabled=amp_cache):
                    _, loss, _ = model(x, y)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        final_loss = float(loss.detach())
        res = (t.seconds / STEPS * 1000, torch.cuda.max_memory_allocated(), final_loss, False)
    except torch.OutOfMemoryError:
        res = (None, torch.cuda.max_memory_allocated(), None, True)
    finally:
        del model, opt, x, y, loss
        clear_cuda()
    return res
# ANCHOR_END: run_case


# 1) 2×2 对照：批 32×256（精度 × 激活重算）
# 2) 长上下文压力测试：批 32×1024（bf16 无重算 vs 重算）
cases = [
    ("fp32 无重算", 32, 256, False, False),
    ("fp32 重算", 32, 256, False, True),
    ("bf16 无重算", 32, 256, True, False),
    ("bf16 重算", 32, 256, True, True),
    ("bf16 1024 无重算", 32, 1024, True, False),
    ("bf16 1024 重算", 32, 1024, True, True),
]

m_tmp = make_gpt(len(v), ctx=256, **SPEC)
print(f"模型：28M 诗 GPT（{fmt_count(count_params(m_tmp))} 参数），计 {STEPS} 步")
del m_tmp

rows = []
points = []
losses_256 = {}
peaks_256 = {}

GB = 1024 ** 3
MB = 1024 ** 2
for label, b, c, amp, ckpt in cases:
    ms, peak, l_end, oom = run_case(b, c, amp, ckpt)
    if c == 256 and not oom:
        points.append({
            "x": round(ms, 1),
            "y": round(peak / GB, 2),
            "label": label,
            "group": "bf16" if amp else "fp32",
        })
        losses_256[(amp, ckpt)] = l_end
        peaks_256[(amp, ckpt)] = peak
    rows.append([
        label,
        f"{b}×{c}",
        "OOM" if oom else f"{ms:.1f} ms",
        f"{peak / GB:.2f} GB" + ("（OOM）" if oom else ""),
        f"{l_end:.4f}" if l_end is not None else "—",
    ])

header = ["配置", "批×长", "每步耗时", "峰值显存", "末步损失"]
print(table(header, rows))
if (True, False) in losses_256 and (True, True) in losses_256:
    diff_bf = abs(losses_256[(True, False)] - losses_256[(True, True)])
    print(f"bf16 32×256 跑完 {WARMUP + STEPS} 步后，开/关重算末步损失之差：{diff_bf:.2e}")
if (False, False) in losses_256 and (False, True) in losses_256:
    diff_fp = abs(losses_256[(False, False)] - losses_256[(False, True)])
    print(f"fp32 32×256 跑完 {WARMUP + STEPS} 步后，开/关重算末步损失之差：{diff_fp:.2e}")

# 验证 bf16 重算峰值略高于 fp32 重算的原因：autocast 默认缓存权重的 bf16 副本（约 2N）
_, peak_nocache, _, oom_nc = run_case(32, 256, True, True, amp_cache=False)
if not oom_nc and (True, True) in peaks_256:
    saved_mb = (peaks_256[(True, True)] - peak_nocache) / MB
    print(f"关闭 autocast 权重缓存（cache_enabled=False）后，bf16 重算峰值：{peak_nocache / GB:.2f} GB（减少 {saved_mb:.1f} MB）")

rec = Rec(__file__)
rec.scatter(
    "tradeoff",
    "28M 模型 32×256：每步耗时与峰值显存权衡",
    points,
    groups=["fp32", "bf16"],
    x={"label": "每步耗时（ms）"},
    y={"label": "峰值显存（GB）"},
    labels="all",
    note=f"28M 诗 GPT，批 32×256，各计 {STEPS} 步平均（本机一次运行）；越靠左下越快越省",
)
rec.table(
    "time_memory",
    "混合精度与激活重算的显存和耗时对照",
    header,
    rows,
    align=["l", "r", "r", "r", "r"],
    note=f"各计 {STEPS} 步（含 {WARMUP} 步预热）后读末步损失；最后两行切到 32×1024（本机一次运行）",
)
rec.save()
