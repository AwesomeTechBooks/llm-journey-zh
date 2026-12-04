"""第 18 章共用：MoE 配置构造、参数/乘加统计、路由负载指标。"""
import math

import torch

from common.gpt import GPTConfig, MoEConfig, build


def make_cfg(vocab_size, moe=None):
    """与第 12 章诗 GPT 相同的骨架（6 层、d=384、6 头、ctx=128），可选换成 MoE 前馈。"""
    return GPTConfig(vocab=vocab_size, moe=moe)


def make_moe_cfg(vocab_size, experts=8, topk=2, mult=0.5, balance="aux", aux_coef=0.01, capacity=0.0):
    """8 专家×192 维（mult=0.5）使总参数与稠密版（1536 维）基本相等。"""
    return make_cfg(
        vocab_size,
        moe=MoEConfig(experts=experts, topk=topk, mult=mult, balance=balance,
                      aux_coef=aux_coef, capacity=capacity),
    )


def build_pair(cfg_a, cfg_b, seed=42, device="cuda"):
    """按同一种子构造两个模型，并把共享键的初始权重从 A 拷给 B，保证对照起点完全一致。"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    a = build(cfg_a).to(device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    b = build(cfg_b).to(device)
    b.load_state_dict(a.state_dict(), strict=False)
    return a, b


# ANCHOR: param_stats
def param_and_mac_stats(model):
    """统计总参数、单 token 激活参数、前馈总参数、前馈激活参数、每 token 前馈乘加（MACs）。"""
    cfg = model.cfg
    total = sum(p.numel() for p in model.parameters())
    ff_total = sum(p.numel() for b in model.blocks for p in b.ff.parameters())
    if cfg.moe is None:
        ff_active = ff_total
        h = int(cfg.mlp_mult * cfg.d)
        ff_macs = cfg.n_layer * 2 * cfg.d * h
    else:
        m = cfg.moe
        expert_p = sum(p.numel() for p in model.blocks[0].ff.experts[0].parameters())
        router_p = sum(p.numel() for p in model.blocks[0].ff.router.parameters())
        shared_p = sum(p.numel() for p in model.blocks[0].ff.shared.parameters())
        ff_active = cfg.n_layer * (router_p + m.topk * expert_p + shared_p)
        h = int(m.mult * cfg.d)
        ff_macs = cfg.n_layer * (cfg.d * m.experts + (m.topk + m.shared) * 2 * cfg.d * h)
    active = total - (ff_total - ff_active)
    return {
        "total": total,
        "active": active,
        "ff_total": ff_total,
        "ff_active": ff_active,
        "ff_macs": ff_macs,
    }
# ANCHOR_END: param_stats


# ANCHOR: route_metrics
def route_metrics(model):
    """读取最近一次前向的路由统计：最大专家负载、负载熵（nat）、丢 token 比例（均跨层平均）。"""
    routes = model.routes()
    max_loads, entropies, drops = [], [], []
    loads = []
    for r in routes:
        load = r["load"].float()                               # [E]，和为 1
        loads.append(load)
        max_loads.append(float(load.max()))
        p = load.clamp_min(1e-12)
        entropies.append(float(-(p * p.log()).sum()))
        drops.append(float(r["dropped"]))
    mean_load = torch.stack(loads).mean(0).tolist()            # 6 层平均的每专家份额
    return {
        "max_load_mean": sum(max_loads) / len(max_loads),      # 各层最大份额的均值（和为 1 口径）
        "max_load_worst": max(max_loads),                      # 最极端那一层的最大份额
        "entropy": sum(entropies) / len(entropies),            # 8 专家均匀时 ln(8) ≈ 2.079
        "dropped": sum(drops) / len(drops),
        "per_layer_max": max_loads,
        "mean_load": mean_load,
        "per_layer_load": [x.tolist() for x in loads],
    }
# ANCHOR_END: route_metrics


def uniform_entropy(experts):
    return math.log(experts)
