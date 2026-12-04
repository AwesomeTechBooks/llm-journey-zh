"""张量并行（TP）：4 进程对 512×512 线性层做列切、行切和两层串联，比对精度与通信量。"""
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from common.fmt import fmt_bytes, table
from common.rec import Rec
from common.train import seed_all
from parallel import (ColParallelLinear, RowParallelLinear, free_port,
                      init_group, ring_allreduce_bytes, setup_mp)

WORLD = 4
B, T, D = 4, 128, 512


def tp_worker(rank, world_size, port, x_cpu, w1, b1, w2, b2, out_dir):
    init_group(rank, world_size, port)
    col = ColParallelLinear(w1, b1, rank, world_size)
    row = RowParallelLinear(w2, b2, rank, world_size)

    # 1) 单层列切：各自算 [B, T, D/4]，all-gather 拼回验证
    with torch.no_grad():
        y_col_local = col(x_cpu)
        gathered = [torch.zeros_like(y_col_local) for _ in range(world_size)]
        dist.all_gather(gathered, y_col_local)
        y_col = torch.cat(gathered, dim=-1)

    # 2) 单层行切：输入按最后一维切 4 份，各自乘再 all-reduce 求和
    with torch.no_grad():
        c = D // world_size
        x_part = x_cpu[..., rank * c:(rank + 1) * c]
        y_row = row(x_part)

    # 3) 两层串联（Megatron MLP）：列切 → GELU → 行切，前向 1 次 all-reduce，反向 1 次 all-reduce
    x_mlp = x_cpu.clone().requires_grad_(True)
    y_mlp = row(F.gelu(col(x_mlp)))
    loss = y_mlp.pow(2).mean()
    loss.backward()

    if rank == 0:
        torch.save({
            "y_col": y_col.detach(),
            "y_row": y_row.detach(),
            "y_mlp": y_mlp.detach(),
            "x_grad": x_mlp.grad.detach(),
        }, Path(out_dir) / "tp.pt")
    dist.destroy_process_group()


def main():
    setup_mp()
    seed_all(0)
    x = torch.randn(B, T, D)
    w1 = torch.randn(D, D) * (D ** -0.5)
    b1 = torch.randn(D) * 0.02
    w2 = torch.randn(D, D) * (D ** -0.5)
    b2 = torch.randn(D) * 0.02

    # 单进程基准
    with torch.no_grad():
        ref_col = F.linear(x, w1, b1)
        ref_row = F.linear(x, w2, b2)
    x_ref = x.clone().requires_grad_(True)
    ref_mlp = F.linear(F.gelu(F.linear(x_ref, w1, b1)), w2, b2)
    ref_mlp.pow(2).mean().backward()

    with tempfile.TemporaryDirectory() as tmp:
        port = free_port()
        mp.spawn(tp_worker, args=(WORLD, port, x, w1, b1, w2, b2, tmp), nprocs=WORLD, join=True)
        res = torch.load(Path(tmp) / "tp.pt", weights_only=True)

    diff_col = float((res["y_col"] - ref_col).abs().max())
    diff_row = float((res["y_row"] - ref_row).abs().max())
    diff_mlp = float((res["y_mlp"] - ref_mlp.detach()).abs().max())
    diff_grad = float((res["x_grad"] - x_ref.grad).abs().max())

    act_bytes = B * T * D * 4                                       # [4, 128, 512] fp32
    ag_bytes = int(round((WORLD - 1) / WORLD * act_bytes))          # 环形 all-gather 每卡发送
    ar_bytes = ring_allreduce_bytes(act_bytes, WORLD)               # 环形 all-reduce 每卡发送

    rows = [
        ["单层列切（512×128×4）", f"{diff_col:.2e}", "all-gather", fmt_bytes(act_bytes), fmt_bytes(ag_bytes)],
        ["单层行切（128×512×4）", f"{diff_row:.2e}", "all-reduce", fmt_bytes(act_bytes), fmt_bytes(ar_bytes)],
        ["列+行串联（前向）", f"{diff_mlp:.2e}", "1×all-reduce", fmt_bytes(act_bytes), fmt_bytes(ar_bytes)],
        ["列+行串联（反向输入梯度）", f"{diff_grad:.2e}", "1×all-reduce", fmt_bytes(act_bytes), fmt_bytes(ar_bytes)],
    ]
    header = ["切分方式", "最大绝对差", "集合通信", "张量字节", "每卡通信量"]
    print(f"矩阵尺寸：{D}×{D}（fp32），输入 [{B}, {T}, {D}]，{WORLD} 进程 gloo")
    print(table(header, rows, align=["l", "r", "l", "r", "r"]))

    # 同一个两层 512×512 块（524,288 参数 + 1,024 偏置），对比 4 路 TP 与 4 路 DP 在不同批大小下的每步通信量
    block_param_bytes = (2 * D * D + 2 * D) * 4
    dp_step_mb = ring_allreduce_bytes(block_param_bytes, WORLD) / (1024 ** 2)
    batches = [1, 4, 16]
    tp_step_mb = [2 * ring_allreduce_bytes(b * T * D * 4, WORLD) / (1024 ** 2) for b in batches]
    dp_vals = [dp_step_mb for _ in batches]

    comm_rows = [[f"批 {b}×{T}", f"{tp:.2f} MB", f"{dp:.2f} MB", f"{tp / dp:.2f}×"]
                 for b, tp, dp in zip(batches, tp_step_mb, dp_vals)]
    print(table(["全局批大小", "TP(4路)每卡/步", "DP(4路)每卡/步", "TP/DP"], comm_rows,
                align=["l", "r", "r", "r"]))

    rec = Rec(__file__)
    rec.table("tp_check", "4 进程张量并行的精度误差与单次通信量", header, rows,
              align=["l", "r", "l", "r", "r"],
              note=f"512×512 线性层，输入 [{B}, {T}, {D}] fp32，与单进程比最大绝对差")
    rec.bar("comm", "两层 512×512 块：TP 与 DP 每步每卡通信量",
            [f"批 {b}×{T}" for b in batches],
            [{"name": "张量并行 (TP=4)", "values": [round(v, 2) for v in tp_step_mb]},
             {"name": "数据并行 (DP=4)", "values": [round(v, 2) for v in dp_vals]}],
            y={"label": "每步每卡通信量（MB）", "min": 0},
            note="TP 含前向与反向各 1 次 all-reduce（随批线性增长）；DP 对参数梯度做 1 次 all-reduce（与批无关）")
    rec.save()


if __name__ == "__main__":
    main()
