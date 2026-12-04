"""第 22 章共用的分布式训练模块（CPU + gloo）。"""
import math
import os
import socket
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from common.gpt import GPT, GPTConfig


def setup_mp():
    """设置多进程共享策略与 gloo 回环网卡，适配容器与单机多进程。"""
    mp.set_sharing_strategy("file_system")
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def init_group(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def small_gpt(vocab_size):
    """约 0.49M 参数的小诗 GPT，适合在 CPU 上 4 进程真跑分布式。"""
    return GPT(GPTConfig(vocab=vocab_size, ctx=64, n_layer=2, n_head=4, d=64))


def ring_allreduce_bytes(nbytes, world_size):
    """环形 all-reduce 每卡发送的字节数：2 × (P - 1) / P × 张量字节数。"""
    return int(round(2 * (world_size - 1) / world_size * nbytes))


def max_param_diff(state_a, state_b):
    return max(float((state_a[k] - state_b[k]).abs().max()) for k in state_a)


def model_param_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def adam_state_bytes(opt):
    total = 0
    for st in opt.state.values():
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st:
                total += st[k].numel() * st[k].element_size()
    return total


# ---------------------------------------------------------------- 22.1 DDP

# ANCHOR: ddp_step
def ddp_step(model, opt, x, y, world_size, average=True):
    """数据并行一步：各卡算 1/P 批的梯度，all-reduce 汇总后各自更新。"""
    opt.zero_grad(set_to_none=True)
    _, loss, _ = model(x, y)                     # x, y: [B/P, T]
    loss.backward()
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        if average:
            p.grad /= world_size                 # 忘了这一行，等效学习率 × P
    opt.step()
    loss_val = loss.detach().clone()
    dist.all_reduce(loss_val, op=dist.ReduceOp.SUM)
    return float(loss_val) / world_size
# ANCHOR_END: ddp_step


# ---------------------------------------------------------------- 22.2 ZeRO-1

class Zero1AdamW:
    """ZeRO-1：每卡保留全量参数和梯度，但只存 1/P 的 Adam 状态 (m, v)。"""

    def __init__(self, model, rank, world_size, lr=1e-3, weight_decay=0.01):
        self.params = list(model.parameters())
        self.rank, self.world_size = rank, world_size
        self.total = sum(p.numel() for p in self.params)
        self.chunk = math.ceil(self.total / world_size)
        flat = self._flatten([p.data for p in self.params])
        s = rank * self.chunk
        self.shard = nn.Parameter(flat[s:s + self.chunk].clone())
        self.opt = torch.optim.AdamW([self.shard], lr=lr, weight_decay=weight_decay)

    def _flatten(self, tensors):
        out = torch.zeros(self.chunk * self.world_size, dtype=tensors[0].dtype)
        off = 0
        for t in tensors:
            n = t.numel()
            out[off:off + n] = t.reshape(-1)
            off += n
        return out

# ANCHOR: zero1_step
    def step(self):
        grads = self._flatten([p.grad for p in self.params])
        grad_shard = torch.zeros(self.chunk, dtype=grads.dtype)
        dist.reduce_scatter(grad_shard, list(grads.chunk(self.world_size)),
                            op=dist.ReduceOp.SUM)
        self.shard.grad = grad_shard / self.world_size
        self.opt.step()                                       # 只更新本卡的 1/P
        gathered = [torch.zeros_like(self.shard.data) for _ in range(self.world_size)]
        dist.all_gather(gathered, self.shard.data)            # 拼回完整参数
        full = torch.cat(gathered)[:self.total]
        off = 0
        for p in self.params:
            n = p.numel()
            p.data.copy_(full[off:off + n].view_as(p))
            off += n
# ANCHOR_END: zero1_step


# ---------------------------------------------------------------- 22.3 张量并行

class _CopyToModelParallel(torch.autograd.Function):
    """Megatron-LM 的 f 算子：前向恒等，反向 all-reduce 梯度。"""
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_out):
        g = grad_out.clone()
        dist.all_reduce(g, op=dist.ReduceOp.SUM)
        return g


class _ReduceFromModelParallel(torch.autograd.Function):
    """Megatron-LM 的 g 算子：前向 all-reduce 求和，反向恒等。"""
    @staticmethod
    def forward(ctx, x):
        y = x.clone()
        dist.all_reduce(y, op=dist.ReduceOp.SUM)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out


# ANCHOR: tp_linear
class ColParallelLinear(nn.Module):
    def __init__(self, weight, bias, rank, world_size):
        super().__init__()
        c = weight.shape[0] // world_size
        s = slice(rank * c, (rank + 1) * c)
        self.weight = nn.Parameter(weight[s].clone())          # [out/P, in]
        self.bias = None if bias is None else nn.Parameter(bias[s].clone())
    def forward(self, x):
        return F.linear(_CopyToModelParallel.apply(x), self.weight, self.bias)

class RowParallelLinear(nn.Module):
    def __init__(self, weight, bias, rank, world_size):
        super().__init__()
        c = weight.shape[1] // world_size
        self.weight = nn.Parameter(weight[:, rank * c:(rank + 1) * c].clone())
        self.bias = None if bias is None else nn.Parameter(bias.clone())
    def forward(self, x):
        y = _ReduceFromModelParallel.apply(F.linear(x, self.weight))
        return y if self.bias is None else y + self.bias
# ANCHOR_END: tp_linear


# ---------------------------------------------------------------- 22.4 流水线并行

def run_gpipe_stage(rank, world_size, stage_mod, micro_xs, micro_ys, M, shape):
    """GPipe 调度：先连续前向 M 个微批（填充→稳态），再反序反向（排空）。"""
    saved, reqs, busy = [], [], 0.0
    # ANCHOR: pipeline_stage
    for m in range(M):                                        # 前向：填充 → 稳态
        x = micro_xs[m] if rank == 0 else torch.empty(shape)
        if rank > 0: dist.recv(x, src=rank - 1)               # 等上一阶段发激活
        x = x.detach().requires_grad_(rank > 0)
        t0 = time.perf_counter(); y = stage_mod(x); busy += time.perf_counter() - t0
        saved.append((x, y))
        if rank < world_size - 1:
            buf = y.detach().contiguous()
            reqs.append((dist.isend(buf, dst=rank + 1), buf))
    for m in range(M - 1, -1, -1):                            # 反向：反序排空
        x, y = saved[m]
        gy = None if rank == world_size - 1 else torch.empty(shape)
        if gy is not None: dist.recv(gy, src=rank + 1)        # 等下一阶段回传梯度
        t0 = time.perf_counter()
        (F.mse_loss(y, micro_ys[m]) / M).backward() if gy is None else y.backward(gy)
        busy += time.perf_counter() - t0
        if rank > 0:
            gbuf = x.grad.contiguous()
            reqs.append((dist.isend(gbuf, dst=rank - 1), gbuf))
    # ANCHOR_END: pipeline_stage
    for r, _ in reqs:
        r.wait()
    return busy, [y.detach() for _, y in saved]
