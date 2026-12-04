"""第 21 章共用：模型尺寸配置、非嵌入参数量、显存拆账、清理显存。"""
import gc

import torch

from common.gpt import GPT, GPTConfig, param_breakdown
from common.train import Timer, count_params

# 四个从 4.7M 到 90M 的诗 GPT 尺寸（和全书其他章一致）
SIZES = [
    ("4.7M", dict(d=256, n_layer=4, n_head=4)),
    ("13M", dict(d=384, n_layer=6, n_head=6)),
    ("28M", dict(d=512, n_layer=8, n_head=8)),
    ("90M", dict(d=768, n_layer=12, n_head=12)),
]


def make_gpt(vocab_size, ctx=128, grad_checkpoint=False, **spec):
    cfg = GPTConfig(vocab=vocab_size, ctx=ctx, grad_checkpoint=grad_checkpoint, **spec)
    return GPT(cfg)


def non_emb_params(model):
    """非嵌入参数量 N：总参数减去词嵌入与位置嵌入（tie=True 时输出层和词嵌入共用）。"""
    parts = param_breakdown(model)
    return count_params(model) - parts.get("嵌入", 0)


# ANCHOR: peak_tflops
def measure_peak_bf16(n=4096, reps=20, device="cuda"):
    """用 4096×4096 的 bf16 矩阵乘量出本机实际能跑到的算力峰值（TFLOP/s）。"""
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    for _ in range(5):
        a @ b
    with Timer() as t:
        for _ in range(reps):
            a @ b
    return 2.0 * (n ** 3) * reps / t.seconds / 1e12
# ANCHOR_END: peak_tflops


# ANCHOR: formula
def state_bytes(n_params, mode="autocast"):
    """按参数量算三块静态显存（字节）：(参数, 梯度, Adam 优化器状态)。

    autocast：PyTorch 默认混合精度（fp32 参数 4 + fp32 梯度 4 + fp32 Adam m/v 8 = 16 B/参数）
    no_master：无 fp32 权重副本（bf16 参数 2 + bf16 梯度 2 + fp32 Adam m/v 8 = 12 B/参数）
    pure_bf16：纯 bf16 参数 + PyTorch 默认 AdamW（2 + 2 + 4 = 8 B/参数）
    """
    if mode == "autocast":
        return 4 * n_params, 4 * n_params, 8 * n_params
    if mode == "no_master":
        return 2 * n_params, 2 * n_params, 8 * n_params
    if mode == "pure_bf16":
        return 2 * n_params, 2 * n_params, 4 * n_params
    raise ValueError(f"未知模式: {mode}")
# ANCHOR_END: formula


def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
