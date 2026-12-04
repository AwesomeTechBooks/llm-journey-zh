"""显存拆账：在 init / fwd / bwd / step 四个点读 allocated，和公式对账。"""
import torch

from budget import SIZES, clear_cuda, make_gpt, state_bytes
from common.fmt import fmt_bytes, table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_batches, seed_all

BATCH = 32
CTX = 128

seed_all(0)
dev = device()
v = vocab()
tokens = lm_tokens("train")
spec_map = dict(SIZES)


# ANCHOR: measure_parts
def measure_parts(spec, pure_bf16=False):
    clear_cuda()
    base = torch.cuda.memory_allocated()
    dtype = torch.bfloat16 if pure_bf16 else torch.float32
    model = make_gpt(len(v), ctx=CTX, **spec).to(device=dev, dtype=dtype)
    m_init = torch.cuda.memory_allocated() - base            # 参数

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=True)
    gen = torch.Generator().manual_seed(0)
    x, y = lm_batches(tokens, BATCH, CTX, gen, dev)
    m_pre = torch.cuda.memory_allocated() - base

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not pure_bf16):
        loss = model(x, y)[1]
    m_fwd = torch.cuda.memory_allocated() - base             # 参数 + 激活（含 logits）
    act = max(0, m_fwd - m_pre)

    loss.backward()
    del loss
    m_bwd = torch.cuda.memory_allocated() - base             # 参数 + 梯度
    grad = max(0, m_bwd - m_pre)

    opt.step()
    m_step = torch.cuda.memory_allocated() - base            # 参数 + 梯度 + Adam m/v
    opt_mem = max(0, m_step - m_bwd)

    # 第二步：四块同时在场时的稳态峰值
    torch.cuda.reset_peak_memory_stats()
    x2, y2 = lm_batches(tokens, BATCH, CTX, gen, dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not pure_bf16):
        loss2 = model(x2, y2)[1]
    opt.zero_grad(set_to_none=True)
    loss2.backward()
    opt.step()
    peak = torch.cuda.max_memory_allocated() - base

    n = count_params(model)
    del model, opt, x, y, x2, y2, loss2
    clear_cuda()
    return n, m_init, grad, opt_mem, act, peak
# ANCHOR_END: measure_parts


# 预热极小模型的前向、反向和优化器步，避免把首次建算子持久工作区的显存算进首组模型
for _pure in (False, True):
    _dt = torch.bfloat16 if _pure else torch.float32
    _m = make_gpt(len(v), ctx=16, d=64, n_layer=1, n_head=2).to(device=dev, dtype=_dt)
    _o = torch.optim.AdamW(_m.parameters(), lr=1e-3, fused=True)
    _x = torch.zeros(2, 16, dtype=torch.long, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not _pure):
        _loss = _m(_x, _x)[1]
    _loss.backward(); _o.step()
    del _m, _o, _x, _loss
    clear_cuda()

cases = [
    ("13M（autocast）", spec_map["13M"], False, "autocast"),
    ("90M（autocast）", spec_map["90M"], False, "autocast"),
    ("90M（纯 bf16）", spec_map["90M"], True, "pure_bf16"),
]

print(f"配置：批 {BATCH} × 长度 {CTX}，PyTorch AdamW（fused=True）")
rows = []
bar_cats = []
bar_p, bar_g, bar_o, bar_a = [], [], [], []
param_counts = {}
MB = 1024 ** 2

for label, spec, pure, mode in cases:
    n, p_m, g_m, o_m, a_m, peak = measure_parts(spec, pure_bf16=pure)
    param_counts[label.split("（")[0]] = fmt_count(n)
    p_f, g_f, o_f = state_bytes(n, mode)
    f_static = p_f + g_f + o_f
    m_static = p_m + g_m + o_m
    f_12 = sum(state_bytes(n, "no_master"))
    bar_cats.append(label)
    bar_p.append(round(p_m / MB, 1))
    bar_g.append(round(g_m / MB, 1))
    bar_o.append(round(o_m / MB, 1))
    bar_a.append(round(a_m / MB, 1))
    rows.append([
        label,
        f"{p_m / MB:.1f}/{p_f / MB:.1f}",
        f"{g_m / MB:.1f}/{g_f / MB:.1f}",
        f"{o_m / MB:.1f}/{o_f / MB:.1f}",
        f"{a_m / MB:.1f}",
        fmt_bytes(m_static),
        fmt_bytes(f_12),
        fmt_bytes(peak),
    ])

header = ["配置", "参数", "梯度", "优化器", "激活", "静态实测", "12B 公式", "稳态峰值"]
print(f"参数量：13M = {param_counts['13M']}，90M = {param_counts['90M']}；前四列单位 MB（测/算）")
print(table(header, rows))

rec = Rec(__file__)
rec.bar(
    "memory_parts",
    "显存四块拆解（实测 MB）",
    bar_cats,
    [
        {"name": "参数", "values": bar_p},
        {"name": "梯度", "values": bar_g},
        {"name": "优化器", "values": bar_o},
        {"name": "激活", "values": bar_a},
    ],
    y={"label": "显存（MB）", "min": 0},
    note=f"批 {BATCH}×{CTX}；在 init/fwd/bwd/step 按 allocated 差值拆出（本机一次运行）",
)
rec.table(
    "vs_formula",
    "四块显存的实测与公式对账",
    header,
    rows,
    align=["l", "r", "r", "r", "r", "r", "r", "r"],
    note=f"前四列单位 MB（测/算）；13M={param_counts['13M']}、90M={param_counts['90M']}（本机一次运行）",
)
rec.save()
