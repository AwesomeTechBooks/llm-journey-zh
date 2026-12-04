"""ZeRO-1：4 进程各持 1/4 的 AdamW 优化器状态，reduce-scatter + all-gather 更新，与单进程比对。"""
import copy
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from common.fmt import fmt_bytes, pct, table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, fmt_count, lm_batches, seed_all
from parallel import (Zero1AdamW, adam_state_bytes, free_port, init_group,
                      max_param_diff, model_param_bytes, setup_mp, small_gpt)

WORLD = 4
STEPS = 5
GLOBAL_B = 32
LR = 1e-3
WD = 0.01


def run_single(init_state, vocab_size, data):
    model = small_gpt(vocab_size)
    model.load_state_dict(copy.deepcopy(init_state))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    losses, states = [], []
    for x, y in data:
        opt.zero_grad(set_to_none=True)
        _, loss, _ = model(x, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
    return losses, states, adam_state_bytes(opt)


def zero1_worker(rank, world_size, port, vocab_size, init_state, data, out_dir):
    init_group(rank, world_size, port)
    model = small_gpt(vocab_size)
    model.load_state_dict(copy.deepcopy(init_state))
    zopt = Zero1AdamW(model, rank, world_size, lr=LR, weight_decay=WD)
    local_b = GLOBAL_B // world_size
    s, e = rank * local_b, (rank + 1) * local_b
    losses, states = [], []
    for x, y in data:
        model.zero_grad(set_to_none=True)
        _, loss, _ = model(x[s:e], y[s:e])
        loss.backward()
        zopt.step()
        loss_val = loss.detach().clone()
        dist.all_reduce(loss_val, op=dist.ReduceOp.SUM)
        losses.append(float(loss_val) / world_size)
        if rank == 0:
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
    if rank == 0:
        torch.save({"losses": losses, "states": states, "opt_bytes": adam_state_bytes(zopt.opt)},
                   Path(out_dir) / "zero1.pt")
    dist.destroy_process_group()


def main():
    setup_mp()
    seed_all(0)
    v = vocab()
    tokens = lm_tokens("train")
    model0 = small_gpt(len(v))
    init_state = {k: val.detach().clone() for k, val in model0.state_dict().items()}
    n_params = count_params(model0)
    w_bytes = model_param_bytes(model0)

    gen = torch.Generator().manual_seed(42)
    data = [lm_batches(tokens, GLOBAL_B, model0.cfg.ctx, gen, device="cpu") for _ in range(STEPS)]

    s_losses, s_states, dp_opt_bytes = run_single(init_state, len(v), data)
    with tempfile.TemporaryDirectory() as tmp:
        port = free_port()
        mp.spawn(zero1_worker, args=(WORLD, port, len(v), init_state, data, tmp), nprocs=WORLD, join=True)
        z = torch.load(Path(tmp) / "zero1.pt", weights_only=True)

    diffs = [max_param_diff(z["states"][i], s_states[i]) for i in range(STEPS)]
    dp_total = w_bytes + w_bytes + dp_opt_bytes
    z1_total = w_bytes + w_bytes + z["opt_bytes"]
    z2_grad = w_bytes / WORLD
    z2_total = w_bytes + z2_grad + z["opt_bytes"]
    z3_w = w_bytes / WORLD
    z3_total = z3_w + z2_grad + z["opt_bytes"]

    print(f"模型：小诗 GPT（{fmt_count(n_params)} 参数，fp32），{WORLD} 进程 AdamW lr={LR}")
    print(f"5 步后 ZeRO-1 与单进程参数最大绝对差：{diffs[-1]:.2e}（每步最大：{max(diffs):.2e}）")
    print(f"单卡优化器状态（m+v）：DP {fmt_bytes(dp_opt_bytes)} → ZeRO-1 {fmt_bytes(z['opt_bytes'])}，"
          f"省下 {fmt_bytes(dp_opt_bytes - z['opt_bytes'])}")

    mem_rows = [
        ["标准 DP（实测）", fmt_bytes(w_bytes), fmt_bytes(w_bytes), fmt_bytes(dp_opt_bytes),
         fmt_bytes(dp_total), pct(dp_total / dp_total)],
        ["ZeRO-1（实测）", fmt_bytes(w_bytes), fmt_bytes(w_bytes), fmt_bytes(z["opt_bytes"]),
         fmt_bytes(z1_total), pct(z1_total / dp_total)],
        ["ZeRO-2（公式估算）", fmt_bytes(w_bytes), fmt_bytes(z2_grad), fmt_bytes(z["opt_bytes"]),
         fmt_bytes(z2_total), pct(z2_total / dp_total)],
        ["ZeRO-3（公式估算）", fmt_bytes(z3_w), fmt_bytes(z2_grad), fmt_bytes(z["opt_bytes"]),
         fmt_bytes(z3_total), pct(z3_total / dp_total)],
    ]
    mem_header = ["方案（P=4，fp32）", "参数 W", "梯度 G", "优化器 m+v", "持久状态合计", "占 DP"]
    print(table(mem_header, mem_rows, align=["l", "r", "r", "r", "r", "r"]))

    step_rows = [[i + 1, f"{s_losses[i]:.4f}", f"{z['losses'][i]:.4f}", f"{diffs[i]:.2e}"]
                 for i in range(STEPS)]
    print(table(["步数", "单进程损失", "ZeRO-1损失", "参数最大绝对差"], step_rows,
                align=["r", "r", "r", "r"]))

    xs = list(range(1, STEPS + 1))
    rec = Rec(__file__)
    rec.table("memory_per_rank", "4 卡每卡持久模型状态内存（DP 与 ZeRO-1/2/3）", mem_header, mem_rows,
              align=["l", "r", "r", "r", "r", "r"],
              note=f"小诗 GPT {fmt_count(n_params)} fp32；仅计持久状态，不含激活与临时缓冲；DP/ZeRO-1 实测，后两行估算")
    rec.curve("loss_match", "ZeRO-1 与单进程 AdamW 的 5 步损失曲线",
              [{"name": "单进程 AdamW", "x": xs, "y": s_losses},
               {"name": "4 进程 ZeRO-1", "x": xs, "y": z["losses"]}],
              x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
              note=f"蓝线（单进程）与橙线（ZeRO-1）在四位小数下重合，5 步后最大参数绝对差 {diffs[-1]:.2e}")
    rec.save()


if __name__ == "__main__":
    main()
