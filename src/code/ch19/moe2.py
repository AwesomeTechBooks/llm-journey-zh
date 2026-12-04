"""第 19 章共用：细粒度/共享专家的配置、同初值构造、参数统计、路由负载。"""
import math

import torch

from common.gpt import GPTConfig, MoEConfig, build


# ANCHOR: configs
def make_cfg(vocab_size, experts, topk, mult, shared=0, balance="aux", aux_coef=0.01, bias_rate=0.001):
    """每个专家的隐藏层 = mult × d。粗 8×192 和细 32×48 的总参数、激活量相同。"""
    return GPTConfig(
        vocab=vocab_size,
        moe=MoEConfig(experts=experts, topk=topk, mult=mult, shared=shared,
                      balance=balance, aux_coef=aux_coef, bias_rate=bias_rate),
    )
# ANCHOR_END: configs


# ANCHOR: build
def build_sequential(cfgs, seed=42, device="cuda"):
    """按同一个种子逐个构造；把前一个模型里形状相同的键拷给后一个，保证共同部分初值一致。

    粗→细：注意力、嵌入、归一化逐键相同，专家和路由器形状不同、各自初始化。
    细→细+共享：先把细模型整个拷过去，再让新增的共享专家保留自己的随机初值。
    """
    models = []
    for cfg in cfgs:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        models.append(build(cfg).to(device))
    for prev, cur in zip(models, models[1:]):
        src, dst = prev.state_dict(), cur.state_dict()
        shared = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
        cur.load_state_dict(shared, strict=False)
    return models
# ANCHOR_END: build


# ANCHOR: params
def param_stats(model):
    """总参数、单 token 激活参数。激活参数 = 总参数 − 每层没被选中的专家参数。"""
    total = sum(p.numel() for p in model.parameters())
    inactive = 0
    if model.cfg.moe is not None:
        for block in model.blocks:
            ff = block.ff
            per_expert = sum(p.numel() for p in ff.experts[0].parameters())
            inactive += (ff.m.experts - ff.m.topk) * per_expert
    return {"total": total, "active": total - inactive}
# ANCHOR_END: params


def route_stats(model):
    """最近一次前向的负载：各层最大份额（按路由次数归一化，均匀 1/E）和负载熵。"""
    loads = [r["load"].float() for r in model.routes()]
    per_layer = [float(x.max()) for x in loads]
    ent = [float(-(x.clamp_min(1e-12) * x.clamp_min(1e-12).log()).sum()) for x in loads]
    return {
        "per_layer_max": per_layer,
        "max_mean": sum(per_layer) / len(per_layer),
        "max_worst": max(per_layer),
        "entropy": sum(ent) / len(ent),
    }


def bias_vectors(model):
    """偏置法每个 MoE 层的 route_bias，[层][专家]。"""
    return [block.ff.route_bias.detach().float().cpu().tolist() for block in model.blocks]


def combos(experts, topk):
    return math.comb(experts, topk)
