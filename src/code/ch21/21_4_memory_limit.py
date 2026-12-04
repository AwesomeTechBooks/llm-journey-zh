"""本机能训多大：90M 和 150M 在长度 256 下倍增 + 二分搜最大批大小。"""
import torch

from budget import SIZES, clear_cuda, make_gpt, state_bytes
from common.fmt import fmt_bytes, table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_batches, seed_all

CTX = 256
SPEC_90 = dict(SIZES)["90M"]
SPEC_150 = dict(d=896, n_layer=15, n_head=14)       # 约 150M 参数（head_dim=64）

seed_all(0)
dev = device()
v = vocab()
tokens = lm_tokens("train")
GB = 1024 ** 3


# ANCHOR: try_batch
def try_batch(spec, batch, ckpt=False):
    """跑 2 步训练，返回 (分配峰值, 预留峰值, OOM 信息或 None)。"""
    clear_cuda(); seed_all(0)
    model = opt = x = y = loss = None
    try:
        model = make_gpt(len(v), ctx=CTX, grad_checkpoint=ckpt, **spec).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=True)
        gen = torch.Generator().manual_seed(0)
        for step in range(2):
            if step == 1:
                torch.cuda.reset_peak_memory_stats()
            x, y = lm_batches(tokens, batch, CTX, gen, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        return torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), None
    except torch.OutOfMemoryError as e:
        msg = str(e).splitlines()[0].split(" Including")[0]
        return torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), msg
    finally:
        del model, opt, x, y, loss; clear_cuda()
# ANCHOR_END: try_batch


def sweep_and_find(spec, start_b=8, max_b=256, ckpt=False):
    pts, resv_map, oom_map = {}, {}, {}
    b = start_b
    last_ok, first_oom = 0, None
    while b <= max_b:
        alloc, resv, err = try_batch(spec, b, ckpt=ckpt)
        if err is None:
            pts[b], resv_map[b] = alloc, resv
            last_ok = b
            b *= 2
        else:
            oom_map[b] = (alloc, resv, err)
            first_oom = b
            break
    if last_ok > 0 and first_oom is not None:
        lo, hi = last_ok, first_oom
        while hi - lo > 1:
            mid = (lo + hi) // 2
            alloc, resv, err = try_batch(spec, mid, ckpt=ckpt)
            if err is None:
                pts[mid], resv_map[mid] = alloc, resv
                lo = mid
            else:
                oom_map[mid] = (alloc, resv, err)
                hi = mid
        last_ok = lo
    elif last_ok == 0:
        for sb in (4, 2, 1):
            alloc, resv, err = try_batch(spec, sb, ckpt=ckpt)
            if err is None:
                pts[sb], resv_map[sb] = alloc, resv
                last_ok = sb
                break
            oom_map[sb] = (alloc, resv, err)
    next_oom = oom_map.get(last_ok + 1)
    return last_ok, sorted(pts.items()), resv_map.get(last_ok, 0), next_oom


free_b, total_b = torch.cuda.mem_get_info()
print(f"GPU 总显存：{total_b / GB:.2f} GB，当前可用：{free_b / GB:.2f} GB；上下文长度 {CTX}")

configs = [
    ("90M（无重算）", SPEC_90, False),
    ("90M（开重算）", SPEC_90, True),
    ("150M（无重算）", SPEC_150, False),
    ("150M（开重算）", SPEC_150, True),
]

series = []
rows = []
oom_notes = []
for name, spec, ckpt in configs:
    m_tmp = make_gpt(len(v), ctx=CTX, **spec)
    n = count_params(m_tmp)
    del m_tmp
    static_16 = sum(state_bytes(n, "autocast"))
    max_b, pts, max_resv, next_oom = sweep_and_find(spec, start_b=8, max_b=256, ckpt=ckpt)
    xs = [b for b, _ in pts]
    ys = [p / GB for _, p in pts]
    if xs:
        series.append({"name": name, "x": xs, "y": ys})
    max_mem = dict(pts).get(max_b, 0)
    # 估算每增加 1 条样本增加的激活显存（用最小和最大可行批斜率）
    if len(pts) >= 2:
        slope_mb = (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0]) / (1024 ** 2)
        slope_str = f"{slope_mb:.1f} MB/条"
    else:
        slope_str = "—"
    rows.append([
        name,
        fmt_count(n),
        fmt_bytes(static_16),
        str(max_b) if max_b else "0（OOM）",
        fmt_bytes(max_mem) if max_b else "—",
        fmt_bytes(max_resv) if max_b else "—",
        slope_str,
    ])
    if next_oom is not None:
        oa, orsv, oerr = next_oom
        oom_notes.append(f"  {name} B={max_b + 1} OOM（已分配 {oa / GB:.2f} GB，已预留 {orsv / GB:.2f} GB）：{oerr}")

header = ["配置", "参数量", "静态(16N)", "最大批 B", "分配峰值", "预留峰值", "激活增量"]
print(table(header, rows))
for s in series:
    pts_s = ", ".join(f"B={b}:{y:.2f}GB" for b, y in zip(s["x"], s["y"]))
    print(f"  {s['name']}：{pts_s}")
for line in oom_notes:
    print(line)

rec = Rec(__file__)
rec.curve(
    "max_batch",
    "90M 与 150M 峰值显存随批大小变化",
    series,
    x={"label": "批大小 B", "min": 0},
    y={"label": "峰值显存（GB）", "min": 0,
       "ref": [{"y": round(free_b / GB, 2), "label": f"可用显存 {free_b / GB:.2f} GB"}]},
    note=f"bf16 autocast，长度 {CTX}，每点跑 2 步取稳态分配峰值（本机一次运行）",
)
rec.table(
    "limit",
    f"8 GB 下 90M 与 150M 的最大批（长度 {CTX}）",
    header,
    rows,
    align=["l", "r", "r", "r", "r", "r", "r"],
    note="静态显存按 autocast 的 16 B/参数计算；激活增量由曲线首尾斜率估算（本机一次运行）",
)
rec.save()
