"""流水线并行（PP）：4 阶段 CPU 流水线实测气泡比例，并按 Qwen3/Granite config 估算五种并行的通信量。"""
import json
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from common.fmt import fmt_bytes, pct, table
from common.paths import model_path
from common.rec import Rec
from common.train import fmt_count, seed_all
from parallel import free_port, init_group, ring_allreduce_bytes, run_gpipe_stage, setup_mp

STAGES = 4
MICRO_LIST = [1, 2, 4, 8, 16]
TOTAL_ROWS = 256
DIM = 512
LAYERS_PER_STAGE = 4
REPEATS = 5


class StageBlock(nn.Module):
    """每个阶段包含 4 个 512×512 线性层，权重可放进缓存且单微批计算远大于通信开销。"""
    def __init__(self, weights):
        super().__init__()
        self.ws = nn.ParameterList([nn.Parameter(w.clone()) for w in weights])

    def forward(self, x):
        for w in self.ws:
            x = F.gelu(x @ w)
        return x


def pp_worker(rank, world_size, port, stage_weights, x_all, y_all, out_dir):
    init_group(rank, world_size, port)
    mod = StageBlock(stage_weights[rank])
    results = []
    # 先热身一次（M=4），避开首次矩阵乘与通信初始化的抖动
    warm_xs = list(x_all.chunk(4)) if rank == 0 else None
    warm_ys = list(y_all.chunk(4)) if rank == world_size - 1 else None
    dist.barrier()
    run_gpipe_stage(rank, world_size, mod, warm_xs, warm_ys, 4, (TOTAL_ROWS // 4, DIM))
    mod.zero_grad(set_to_none=True)

    first_grad_norm = None
    out_m4 = None
    for M in MICRO_LIST:
        micro_xs = list(x_all.chunk(M)) if rank == 0 else None
        micro_ys = list(y_all.chunk(M)) if rank == world_size - 1 else None
        shape = (TOTAL_ROWS // M, DIM)
        wall_sum, busy_sum = 0.0, 0.0
        for rep in range(REPEATS):
            mod.zero_grad(set_to_none=True)
            dist.barrier()
            t0 = time.perf_counter()
            busy, outs = run_gpipe_stage(rank, world_size, mod, micro_xs, micro_ys, M, shape)
            dist.barrier()
            wall = time.perf_counter() - t0
            wall_sum += wall
            busy_sum += busy
            if M == 4 and rep == 0 and rank == world_size - 1:
                out_m4 = torch.cat(outs, dim=0)
            if M == 4 and rep == 0 and rank == 0:
                first_grad_norm = float(mod.ws[0].grad.norm())
        stat = torch.tensor([busy_sum / REPEATS, wall_sum / REPEATS])
        all_stats = [torch.zeros_like(stat) for _ in range(world_size)]
        dist.all_gather(all_stats, stat)
        if rank == 0:
            mean_busy = sum(float(s[0]) for s in all_stats) / world_size
            wall_avg = max(float(s[1]) for s in all_stats)
            results.append((M, wall_avg * 1000, mean_busy * 1000, max(0.0, 1.0 - mean_busy / wall_avg)))
    if rank == world_size - 1:
        torch.save(out_m4, Path(out_dir) / "out_m4.pt")
    if rank == 0:
        torch.save({"results": results, "grad0_norm": first_grad_norm}, Path(out_dir) / "pp.pt")
    dist.destroy_process_group()


def load_cfg(name):
    return json.loads((Path(model_path(name)) / "config.json").read_text(encoding="utf-8"))


def estimate_params(cfg):
    d = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    V = cfg["vocab_size"]
    h = cfg["num_attention_heads"]
    h_kv = cfg["num_key_value_heads"]
    hd = cfg.get("head_dim", d // h)
    inter = cfg["intermediate_size"]
    n_exp = cfg.get("num_local_experts", 1)
    embed = V * d * (1 if cfg.get("tie_word_embeddings", True) else 2)
    attn = d * (h * hd + 2 * h_kv * hd) + (h * hd) * d
    ffn = n_exp * (3 * d * inter) + (d * n_exp if n_exp > 1 else 0)
    norms = 2 * d
    return embed + L * (attn + ffn + norms) + d


def comm_estimates(cfg, P=4, B=4, T=1024, elem=2):
    """给定模型 config，估算 P=4 卡、全局批 B×T、bf16 下一训练步（前向+反向）的每卡通信字节。"""
    d = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    h = cfg["num_attention_heads"]
    h_kv = cfg["num_key_value_heads"]
    hd = cfg.get("head_dim", d // h)
    n_exp = cfg.get("num_local_experts", 0)
    topk = cfg.get("num_experts_per_tok", 0)
    n_params = estimate_params(cfg)

    act = B * T * d * elem
    dp = ring_allreduce_bytes(n_params * elem, P)
    tp = 4 * L * ring_allreduce_bytes(act, P)
    pp = 2 * act
    ep = int(4 * L * ((P - 1) / P) * topk * (B * T / P) * d * elem) if n_exp > 1 else None
    kv_chunk = 2 * B * (T / P) * (h_kv * hd) * elem
    cp = int(3 * L * (P - 1) * kv_chunk)
    return n_params, {"DP": dp, "TP": tp, "PP": pp, "EP": ep, "CP": cp}


def main():
    setup_mp()
    seed_all(0)
    stage_weights = [[torch.randn(DIM, DIM) * (DIM ** -0.5) for _ in range(LAYERS_PER_STAGE)] for _ in range(STAGES)]
    x_all = torch.randn(TOTAL_ROWS, DIM)
    y_all = torch.randn(TOTAL_ROWS, DIM)

    # 单进程等价性基准
    mods = [StageBlock(ws) for ws in stage_weights]
    x_ref = x_all.clone()
    for m in mods:
        x_ref = m(x_ref)
    F.mse_loss(x_ref, y_all).backward()
    ref_grad0_norm = float(mods[0].ws[0].grad.norm())

    with tempfile.TemporaryDirectory() as tmp:
        port = free_port()
        mp.spawn(pp_worker, args=(STAGES, port, stage_weights, x_all, y_all, tmp), nprocs=STAGES, join=True)
        pp_res = torch.load(Path(tmp) / "pp.pt", weights_only=True)
        out_m4 = torch.load(Path(tmp) / "out_m4.pt", weights_only=True)

    out_diff = float((out_m4 - x_ref.detach()).abs().max())
    grad_diff = abs(pp_res["grad0_norm"] - ref_grad0_norm)
    print(f"4 阶段 CPU 流水线（每阶段 {LAYERS_PER_STAGE}×{DIM}×{DIM}，总批 {TOTAL_ROWS}，{REPEATS} 次均值）")
    print(f"M=4 流水线 vs 单进程：输出最大绝对差 {out_diff:.2e}，第 0 阶段梯度范数差 {grad_diff:.2e}")

    b_rows, meas_pct, theo_pct = [], [], []
    for M, wall_ms, busy_ms, b_meas in pp_res["results"]:
        b_theo = (STAGES - 1) / (M + STAGES - 1)
        meas_pct.append(round(b_meas * 100, 2))
        theo_pct.append(round(b_theo * 100, 2))
        b_rows.append([M, TOTAL_ROWS // M, f"{wall_ms:.1f}", f"{busy_ms:.1f}", pct(b_meas), pct(b_theo)])
    print(table(["微批数 M", "微批大小", "总耗时(ms)", "平均忙碌(ms)", "实测气泡", "公式气泡"],
                b_rows, align=["r", "r", "r", "r", "r", "r"]))

    # 读取 Qwen3-0.6B 与 Granite MoE 的 config，估算 5 种并行的每步每卡通信量
    q_cfg = load_cfg("Qwen3-0.6B")
    g_cfg = load_cfg("granite-3.1-1b-a400m-instruct")
    q_n, q_comm = comm_estimates(q_cfg)
    g_n, g_comm = comm_estimates(g_cfg)

    print(f"\n按 config 估算每步每卡通信量（P=4，全局批 4×1024，bf16）：")
    print(f"Qwen3-0.6B（估算 {fmt_count(q_n)}，稠密 28 层）；Granite-1B-MoE（估算 {fmt_count(g_n)}，24 层 32 专家 top-8）")
    meta = [
        ("DP（数据）", "DP", "all-reduce 全量梯度"),
        ("TP（张量）", "TP", "每层 4 次 all-reduce 激活"),
        ("PP（流水线）", "PP", "阶段边界点对点传激活/梯度"),
        ("EP（专家）", "EP", "每层 4 次 all-to-all（只算）"),
        ("CP（上下文）", "CP", "每层绕环传 K、V（只算）"),
    ]
    c_rows = []
    for label, key, op in meta:
        qv = "—" if q_comm[key] is None else fmt_bytes(q_comm[key])
        gv = "—" if g_comm[key] is None else fmt_bytes(g_comm[key])
        c_rows.append([label, op, qv, gv])
    c_header = ["并行方式", "主要通信", "Qwen3-0.6B", "Granite MoE"]
    print(table(c_header, c_rows, align=["l", "l", "r", "r"]))

    rec = Rec(__file__)
    rec.bar("bubble", "4 阶段流水线气泡比例：实测 vs 理论公式",
            [f"M={M}" for M in MICRO_LIST],
            [{"name": "实测气泡（CPU 4 进程）", "values": [round(v, 1) for v in meas_pct]},
             {"name": "公式 (K-1)/(M+K-1)", "values": [round(v, 1) for v in theo_pct]}],
            y={"label": "气泡比例（%）", "min": 0, "max": 100},
            note=f"K=4 阶段，总批 {TOTAL_ROWS} 切成 M 个微批；本机一次运行（{REPEATS} 次均值）")
    rec.table("comm_volume", "五种并行的每步每卡通信量估算（P=4，bf16）",
              c_header, c_rows, align=["l", "l", "r", "r"],
              note="全局批 4×1024，仅算每卡发送量；无重算、EP 均衡路由、CP 按环形传 K/V 算")
    rec.save()


if __name__ == "__main__":
    main()
