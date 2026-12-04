"""数据并行（DDP）：4 进程各算 1/4 批，all-reduce 求平均后与单进程逐步比对；对比忘了除以 4。"""
import copy
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from common.fmt import fmt_bytes, table
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, fmt_count, lm_batches, seed_all
from parallel import (ddp_step, free_port, init_group, max_param_diff,
                      model_param_bytes, ring_allreduce_bytes, setup_mp, small_gpt)

WORLD = 4
STEPS = 5
GLOBAL_B = 32
LR = 0.5


def run_single(init_state, vocab_size, data):
    model = small_gpt(vocab_size)
    model.load_state_dict(copy.deepcopy(init_state))
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    losses, states = [], []
    for x, y in data:
        opt.zero_grad(set_to_none=True)
        _, loss, _ = model(x, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
    return losses, states


def ddp_worker(rank, world_size, port, vocab_size, init_state, data, average, out_dir):
    init_group(rank, world_size, port)
    model = small_gpt(vocab_size)
    model.load_state_dict(copy.deepcopy(init_state))
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    local_b = GLOBAL_B // world_size
    s, e = rank * local_b, (rank + 1) * local_b
    losses, states = [], []
    for x, y in data:
        loss = ddp_step(model, opt, x[s:e], y[s:e], world_size, average=average)
        losses.append(loss)
        if rank == 0:
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
    # 检查 4 个进程 5 步后参数是否一致
    flat = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    gathered = [torch.zeros_like(flat) for _ in range(world_size)]
    dist.all_gather(gathered, flat)
    if rank == 0:
        rank_sync = max(float((g - gathered[0]).abs().max()) for g in gathered[1:])
        torch.save({"losses": losses, "states": states, "rank_sync": rank_sync},
                   Path(out_dir) / ("mean.pt" if average else "sum.pt"))
    dist.destroy_process_group()


def run_ddp(vocab_size, init_state, data, average, out_dir):
    port = free_port()
    mp.spawn(ddp_worker,
             args=(WORLD, port, vocab_size, init_state, data, average, out_dir),
             nprocs=WORLD, join=True)
    return torch.load(Path(out_dir) / ("mean.pt" if average else "sum.pt"), weights_only=True)


def main():
    setup_mp()
    seed_all(0)
    v = vocab()
    tokens = lm_tokens("train")
    model0 = small_gpt(len(v))
    init_state = {k: val.detach().clone() for k, val in model0.state_dict().items()}
    n_params = count_params(model0)
    grad_bytes = model_param_bytes(model0)
    comm_per_step = ring_allreduce_bytes(grad_bytes, WORLD)

    gen = torch.Generator().manual_seed(42)
    data = [lm_batches(tokens, GLOBAL_B, model0.cfg.ctx, gen, device="cpu") for _ in range(STEPS + 1)]
    train_data, eval_x, eval_y = data[:STEPS], data[STEPS][0], data[STEPS][1]

    s_losses, s_states = run_single(init_state, len(v), train_data)
    with tempfile.TemporaryDirectory() as tmp:
        r_mean = run_ddp(len(v), init_state, train_data, True, tmp)
        r_sum = run_ddp(len(v), init_state, train_data, False, tmp)

    # 再补一步只前向的损失，看见第 5 步更新后的效果
    def eval_loss(state):
        m = small_gpt(len(v))
        m.load_state_dict(state)
        with torch.no_grad():
            return float(m(eval_x, eval_y)[1])

    s_curve = s_losses + [eval_loss(s_states[-1])]
    m_curve = r_mean["losses"] + [eval_loss(r_mean["states"][-1])]
    u_curve = r_sum["losses"] + [eval_loss(r_sum["states"][-1])]

    print(f"模型：小诗 GPT（{fmt_count(n_params)} 参数，fp32 梯度 {fmt_bytes(grad_bytes)}），"
          f"总批 {GLOBAL_B}×{model0.cfg.ctx}，{WORLD} 进程 gloo，SGD lr={LR}")
    print(f"每步环形 all-reduce 每卡通信量：{fmt_bytes(comm_per_step)}")
    print(f"5 步后 4 个进程之间参数最大绝对差（平均版）：{r_mean['rank_sync']:.2e}")

    rows = []
    for i in range(STEPS):
        dm = max_param_diff(r_mean["states"][i], s_states[i])
        du = max_param_diff(r_sum["states"][i], s_states[i])
        rows.append([i + 1, f"{s_losses[i]:.4f}", f"{r_mean['losses'][i]:.4f}",
                     f"{dm:.2e}", f"{r_sum['losses'][i]:.4f}", f"{du:.2e}"])
    header = ["步数", "单进程损失", "DDP平均损失", "参数差(平均)", "未除4损失", "参数差(未除4)"]
    print(table(header, rows, align=["r", "r", "r", "r", "r", "r"]))
    print(f"第 5 步更新后同批损失：单进程 {s_curve[-1]:.4f} / DDP平均 {m_curve[-1]:.4f} / 未除4 {u_curve[-1]:.4f}")

    xs = list(range(1, STEPS + 2))
    rec = Rec(__file__)
    rec.curve("loss_match", "单进程、4 进程 DDP（平均）与忘了除以 4 的损失",
              [{"name": "单进程（整批 32）", "x": xs, "y": s_curve},
               {"name": "4 进程 DDP（梯度求平均）", "x": xs, "y": m_curve},
               {"name": "4 进程未除 4（等效 lr×4）", "x": xs, "y": u_curve}],
              x={"label": "步数（第 6 点为第 5 步更新后的前向损失）"},
              y={"label": "交叉熵（nat）"},
              note=f"小诗 GPT {fmt_count(n_params)}，SGD lr={LR}；蓝线（单进程）与橙线（DDP）重合，精确值见下表")
    rec.table("grad_diff", "每步参数偏差（4 进程 vs 单进程）", header, rows,
              align=["r", "r", "r", "r", "r", "r"],
              note=f"5 步后 4 进程彼此参数最大差 {r_mean['rank_sync']:.2e}；每步每卡环形 all-reduce 通信量 {fmt_bytes(comm_per_step)}")
    rec.save()


if __name__ == "__main__":
    main()
