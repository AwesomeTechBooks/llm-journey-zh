"""31.3 AWQ 与 SmoothQuant：保护 1% 显著权重、激活感知缩放与 W8A8 难度迁移。"""
import math

import torch
import torch.nn as nn

from ch30.quant import quantize_asym, quantize_sym
from ch31.quant_llm import (
    apply_rtn,
    awq_search_scale,
    clone_linear_weights,
    eval_ppl,
    iter_decoder_linears,
    poem_chunks,
    restore_linear_weights,
)
from common import fmt, hf, poems
from common.rec import Rec
from common.train import Timer, seed_all

TEST_CHUNKS = 32
CAL_CHUNKS = 32
SEQ_LEN = 512
BATCH = 4
SAMPLE_TOKENS = 512


@torch.no_grad()
def collect_act_stats(model, cal_chunks, device):
    """在校准块上收集每个解码层线性层的输入通道统计：平均绝对值、最大绝对值与少量抽样激活。"""
    stats = {}
    hooks = []
    for name, mod in iter_decoder_linears(model):
        d = mod.in_features
        stats[name] = {
            "sum": torch.zeros(d, dtype=torch.float64, device=device),
            "max": torch.zeros(d, dtype=torch.float32, device=device),
            "n": 0,
            "sample": None,
        }

        def make_hook(nm):
            def fn(m, inp):
                x = inp[0].reshape(-1, m.in_features).float()
                st = stats[nm]
                st["sum"] += x.abs().sum(dim=0).double()
                st["max"] = torch.maximum(st["max"], x.abs().amax(dim=0))
                st["n"] += x.shape[0]
                if st["sample"] is None:
                    step = max(1, x.shape[0] // SAMPLE_TOKENS)
                    st["sample"] = x[::step][:SAMPLE_TOKENS].cpu()
            return fn

        hooks.append(mod.register_forward_pre_hook(make_hook(name)))

    for i in range(0, cal_chunks.shape[0], BATCH):
        model(cal_chunks[i : i + BATCH].to(device), use_cache=False)
    for h in hooks:
        h.remove()

    out = {}
    for name, st in stats.items():
        out[name] = {
            "mean": (st["sum"] / max(1, st["n"])).float().cpu(),
            "max": st["max"].cpu(),
            "sample": st["sample"],
        }
    return out


@torch.no_grad()
def apply_protect_top1pct(model, act_stats, by="activation", bits=4, group_size=128):
    """把每层排名前 1% 的输入通道保留全精度（bf16），其余 99% 做 4 位分组 RTN。"""
    for name, mod in iter_decoder_linears(model):
        w = mod.weight.data.float()                             # [d_out, d_in]
        k = max(1, int(round(w.shape[1] * 0.01)))
        score = act_stats[name]["mean"].to(w.device) if by == "activation" else w.abs().mean(dim=0)
        top_idx = torch.topk(score, k=k).indices
        wq = quantize_asym(w, bits=bits, granularity="group", group_size=group_size)
        wq[:, top_idx] = w[:, top_idx]                          # 1% 显著通道保留原精度
        mod.weight.data.copy_(wq.to(mod.weight.dtype))


@torch.no_grad()
def apply_awq(model, act_stats, bits=4, group_size=128, n_grid=20):
    """对每层搜索最佳通道缩放因子 s = s_x^alpha，做等价缩放后再 4 位 RTN 量化。"""
    alphas = []
    for name, mod in iter_decoder_linears(model):
        w = mod.weight.data
        x_s = act_stats[name]["sample"].to(w.device)
        act_m = act_stats[name]["mean"].to(w.device)
        w_eff, alpha, _ = awq_search_scale(w, x_s, act_m, bits=bits, group_size=group_size, n_grid=n_grid)
        mod.weight.data.copy_(w_eff.to(w.dtype))
        alphas.append(alpha)
    return sum(alphas) / len(alphas)


# ANCHOR: smoothquant_core
def _smooth_weight(w, a_max, alpha):                            # w: [d_out, d_in], a_max: [d_in]
    if alpha is None:
        s = torch.ones(w.shape[1], device=w.device, dtype=torch.float32)
    else:
        w_max = w.abs().amax(dim=0).clamp(min=1e-5)
        s = (a_max.clamp(min=1e-5).pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1e-5)
    wq = quantize_sym(w * s.unsqueeze(0), bits=8, granularity="channel", axis=-1)
    return wq, s


def _quant_act_int8(x, inv_scale, act_gran="token"):            # x: [B, T, d_in]
    xs = x.float() * inv_scale                                  # 激活除以 s，与权重乘 s 抵消
    amax = xs.abs().amax(dim=-1, keepdim=True) if act_gran == "token" else xs.abs().amax()
    step = amax.clamp(min=1e-12) / 127.0
    q = torch.round(xs / step).clamp(-127, 127)
    return xs, q, (q * step).to(x.dtype)
# ANCHOR_END: smoothquant_core


# ANCHOR: smoothquant_sim
@torch.no_grad()
def eval_smoothquant_w8a8(model, saved, act_stats, test_chunks, alpha=None, act_gran="token", device="cuda"):
    """SmoothQuant W8A8 模拟：权重按通道 int8，激活按 token（或整张量）int8；alpha=None 表示不平滑。"""
    restore_linear_weights(model, saved)
    scales = {}
    for name, mod in iter_decoder_linears(model):
        w = mod.weight.data.float()                             # [d_out, d_in]
        a_max = act_stats[name]["max"].to(device)
        wq, s = _smooth_weight(w, a_max, alpha)
        scales[name] = s
        mod.weight.data.copy_(wq.to(mod.weight.dtype))

    # 统计全部层激活的归零比例、饱和比例，并抓第 26 层 down_proj 通道峰值供直方图对比
    stat = {"zero_num": 0, "nz_den": 0, "sat_num": 0, "tot_den": 0, "l26_max": None}
    hooks = []
    for name, mod in iter_decoder_linears(model):
        inv_s = (1.0 / scales[name]).to(device)
        is_l26 = name == "layers.26.mlp.down_proj"

        def make_pre(inv_scale, record_l26):
            def pre_hook(m, inp):
                x, q, xq = _quant_act_int8(inp[0], inv_scale, act_gran=act_gran)
                if record_l26:
                    cmax = x.abs().amax(dim=(0, 1))
                    stat["l26_max"] = cmax if stat["l26_max"] is None else torch.maximum(stat["l26_max"], cmax)
                    nz = x != 0
                    stat["zero_num"] += int(((q == 0) & nz).sum().item())
                    stat["nz_den"] += int(nz.sum().item())
                    stat["sat_num"] += int((q.abs() == 127).sum().item())
                    stat["tot_den"] += int(q.numel())
                return (xq,)
            return pre_hook

        hooks.append(mod.register_forward_pre_hook(make_pre(inv_s, is_l26)))

    try:
        ppl_res = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
    finally:
        for h in hooks:
            h.remove()

    l26 = stat["l26_max"].cpu()
    return {
        "ppl": ppl_res["ppl"],
        "ppl_std": ppl_res["ppl_std"],
        "l26_max_val": float(l26.max().item()),
        "l26_med_val": float(l26.median().item()),
        "l26_ratio": float(l26.max().item() / max(l26.median().item(), 1e-8)),
        "zero_frac": stat["zero_num"] / max(1, stat["nz_den"]),
        "sat_frac": stat["sat_num"] / max(1, stat["tot_den"]),
        "l26_chan_max": l26,
    }
# ANCHOR_END: smoothquant_sim


def main():
    seed_all(0)
    device = "cuda"
    with Timer() as total_t:
        tok, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=device)
        test_chunks = poem_chunks(tok, split="test", n_chunks=TEST_CHUNKS, seq_len=SEQ_LEN)
        test_lines = set(poems.lm_text("test").splitlines())
        cal_chunks = poem_chunks(tok, split="train", n_chunks=CAL_CHUNKS, seq_len=SEQ_LEN, exclude_texts=test_lines)
        saved = clone_linear_weights(model)

        act_stats = collect_act_stats(model, cal_chunks, device)

        # 第一部分：AWQ 与 1% 显著权重保护（4 位 group=128）
        awq_rows = []
        base = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        awq_rows.append(("BF16 基线", base["ppl"], base["ppl_std"], "无量化"))

        restore_linear_weights(model, saved)
        apply_rtn(model, bits=4, granularity="group", group_size=128, asymmetric=True)
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        awq_rows.append(("RTN 4位", st["ppl"], st["ppl_std"], "group=128"))

        restore_linear_weights(model, saved)
        apply_protect_top1pct(model, act_stats, by="weight", bits=4, group_size=128)
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        awq_rows.append(("按权重护1%", st["ppl"], st["ppl_std"], "混合精度"))

        restore_linear_weights(model, saved)
        apply_protect_top1pct(model, act_stats, by="activation", bits=4, group_size=128)
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        awq_rows.append(("按激活护1%", st["ppl"], st["ppl_std"], "混合精度"))

        restore_linear_weights(model, saved)
        mean_alpha = apply_awq(model, act_stats, bits=4, group_size=128, n_grid=20)
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        awq_rows.append(("AWQ 4位", st["ppl"], st["ppl_std"], f"均α={mean_alpha:.2f}"))

        # 第二部分：SmoothQuant W8A8 模拟（扫描 α，并加一组未平滑整张量激活对照）
        sq_configs = [
            ("W8A8 整张量(无平滑)", None, "tensor"),
            ("W8A8 逐token(无平滑)", None, "token"),
            ("SmoothQuant α=0.3", 0.3, "token"),
            ("SmoothQuant α=0.5", 0.5, "token"),
            ("SmoothQuant α=0.7", 0.7, "token"),
            ("SmoothQuant α=0.85", 0.85, "token"),
        ]
        sq_rows = []
        hist_before = hist_after = None
        for label, alpha, gran in sq_configs:
            r = eval_smoothquant_w8a8(model, saved, act_stats, test_chunks, alpha=alpha, act_gran=gran, device=device)
            sq_rows.append((label, r))
            if alpha is None and gran == "token":
                hist_before = r["l26_chan_max"]
            if alpha == 0.5:
                hist_after = r["l26_chan_max"]

    print(f"第一部分：AWQ 与 1% 显著权重保护（Qwen3-0.6B，4 位 group=128，评测 {TEST_CHUNKS}×{SEQ_LEN}）：")
    print(fmt.table(
        ["方法", "困惑度", "块标准差", "较BF16增量", "说明"],
        [[m, f"{p:.2f}", f"±{sd:.2f}", f"{p - base['ppl']:+.2f}", note] for m, p, sd, note in awq_rows],
    ))

    print("\n第二部分：SmoothQuant W8A8 模拟（权重按通道 int8，第 26 层 down_proj 激活范围与归零比例）：")
    print(fmt.table(
        ["设置", "困惑度", "L26最大", "L26最大/中位", "L26归零率", "L26饱和率"],
        [
            [
                lbl, f"{r['ppl']:.2f}", f"{r['l26_max_val']:.1f}", f"{r['l26_ratio']:.1f}x",
                fmt.pct(r["zero_frac"], 2), fmt.pct(r["sat_frac"], 3),
            ]
            for lbl, r in sq_rows
        ],
    ))
    print(f"\n总耗时：{total_t.seconds:.1f}s")

    rec = Rec(__file__)
    # 合并 AWQ 组与 SmoothQuant 关键组到 awq 柱状图（不含可能爆炸的整张量组，避免拉坏坐标）
    bar_items = [(m, p) for m, p, _, _ in awq_rows] + [
        (lbl.replace("SmoothQuant ", "SQ "), r["ppl"]) for lbl, r in sq_rows if "整张量" not in lbl
    ]
    rec.bar(
        "awq",
        "AWQ 4 位与 SmoothQuant 困惑度对比",
        categories=[k for k, _ in bar_items],
        series=[{"name": "困惑度", "values": [v for _, v in bar_items]}],
        y={"label": "困惑度（越低越好）", "min": 0},
        horizontal=True,
        note=f"留出唐诗 {TEST_CHUNKS}×{SEQ_LEN}；AWQ 为 4 位 group=128，SQ 为权重按通道/激活按 token int8",
    )

    # 第 26 层 down_proj 各通道最大绝对值的对数分布：平滑前 vs SmoothQuant α=0.5
    lb = torch.log10(hist_before.clamp(min=1e-2))
    la = torch.log10(hist_after.clamp(min=1e-2))
    max_b = float(lb.max().item())
    max_a = float(la.max().item())
    lo_e = math.floor(min(lb.min().item(), la.min().item()) * 2) / 2
    hi_e = math.ceil((max(max_b, max_a) + 0.9) * 2) / 2         # 右端留出空间放置峰值虚线标签
    n_bins = 30
    edges = [lo_e + i * (hi_e - lo_e) / n_bins for i in range(n_bins + 1)]
    c_before = torch.histogram(lb, bins=torch.tensor(edges)).hist.int().tolist()
    c_after = torch.histogram(la, bins=torch.tensor(edges)).hist.int().tolist()
    rec.hist(
        "smooth",
        "第 26 层通道峰值：平滑前后分布对比",
        edges=edges,
        series=[
            {"name": "平滑前 (s=1)", "counts": c_before},
            {"name": "SmoothQuant (α=0.5)", "counts": c_after},
        ],
        x={"label": "通道最大绝对值的对数 log10(max|X_j|)"},
        y={"label": "通道数（共 3072 个）", "log": True},
        marks=[
            {"x": max_a, "label": f"平滑后 {max_a:.2f}"},
            {"x": max_b, "label": f"平滑前 {max_b:.2f}"},
        ],
        note="横轴每增 1 代表幅值扩大 10 倍；虚线标出平滑前后最大通道位置（计数为 1 的箱在对数底线处）",
    )
    rec.save()


if __name__ == "__main__":
    main()
