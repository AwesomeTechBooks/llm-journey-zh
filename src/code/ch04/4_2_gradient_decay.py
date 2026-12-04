# timeout: 180
# needs: ch04/4_1_long_distance
"""最后一步的损失，对每个时刻的隐状态还能有多少梯度。

RNN 量 h_t，LSTM 量细胞状态 c_t（它才是跨步保存的那条记忆）。
横轴 0 是 <eos> 那一步，往右是离结尾越来越远。
"""
import torch
import torch.nn.functional as F

from common.fmt import table
from common.paths import ckpt
from common.rec import Rec
from lstm import manual_gates
from recall import RecallTask, load_model


def rnn_grads(model, x, y):
    e = model.emb(x)
    B, T, _ = e.shape
    h = torch.zeros(B, model.rnn.hidden_size, device=x.device)
    hs = []
    for t in range(T):
        h = torch.tanh(F.linear(e[:, t], model.rnn.weight_ih_l0, model.rnn.bias_ih_l0) +
                       F.linear(h, model.rnn.weight_hh_l0, model.rnn.bias_hh_l0))
        hs.append(h)
    loss = F.cross_entropy(model.out(hs[-1]), y)
    grads = torch.autograd.grad(loss, hs)
    return [(g.flatten(1).norm(dim=1)).mean().item() for g in grads], None


def lstm_grads(model, x, y):
    g = manual_gates(model, x, return_lists=True)
    loss = F.cross_entropy(model.out(g["h"][-1]), y)
    grads = torch.autograd.grad(loss, g["c"])              # 每个 c_t 一个
    f = torch.stack(g["f"])                               # [T, B, H]
    stats = {"mean": f.mean().item(), "first": f.mean(dim=(1, 2))[0].item(),
             "last": f.mean(dim=(1, 2))[-1].item(),
             "min": f.mean(dim=(1, 2)).min().item(),
             "max": f.mean(dim=(1, 2)).max().item()}
    return [(g.flatten(1).norm(dim=1)).mean().item() for g in grads], stats


test = RecallTask("test", seed=123)
x, y = test.fixed(80, n=64)
curves = {}
for kind, name, fn in [("rnn", "RNN（h_t）", rnn_grads),
                       ("lstm", "LSTM（c_t）", lstm_grads)]:
    model, _ = load_model(ckpt(f"ch04/recall_{kind}.pt"))
    model.eval()
    norms, f_stats = fn(model, x, y)
    curves[name] = norms
    print(f"{name}：第 0 步（<eos>）{norms[-1]:.3g}，"
          f"第 40 步 {norms[-41]:.3g}，第 80 步 {norms[0]:.3g}，"
          f"首尾比 {norms[0] / norms[-1]:.2g}")
    if f_stats:
        print(f"  同一批 L=80 序列上的遗忘门：均值 {f_stats['mean']:.3f}，"
              f"第 1 步 {f_stats['first']:.3f}，<eos> 那步 {f_stats['last']:.3f}，"
              f"单步均值范围 {f_stats['min']:.3f}–{f_stats['max']:.3f}")

print()
rows = []
for d in [0, 10, 20, 40, 60, 80]:
    rows.append([f"{d} 步"] + [f"{curves[n][-1 - d]:.3g}" for n in curves])
print(table(["离结尾", "RNN（h_t）", "LSTM（c_t）"], rows))

rec = Rec(__file__)
series = []
for name, norms in curves.items():
    xs, ys = [], []
    for d, v in enumerate(norms[::-1]):
        if v > 0:                       # float32 下溢成 0 的点画不到对数轴上
            xs.append(d)
            ys.append(v)
    series.append({"name": name, "x": xs, "y": ys})
rec.curve("grad", "最后一步损失对每个时刻状态的梯度范数",
          series, x={"label": "离结尾的步数"}, y={"label": "梯度范数", "log": True},
          note="L=80 的一批 64 段测试序列；每个时刻先在批内取 L2 范数再平均；下溢成 0 的点不画")
if "LSTM（c_t）" in curves:
    f_stats = None
    model, _ = load_model(ckpt("ch04/recall_lstm.pt"))
    model.eval()
    _, f_stats = lstm_grads(model, x, y)
    rec.table("forget", "同一批延迟回忆序列上的遗忘门",
              ["统计", "遗忘门均值"],
              [["全批全时刻", f"{f_stats['mean']:.3f}"],
               ["第 1 步（开头）", f"{f_stats['first']:.3f}"],
               ["最后一步（<eos>）", f"{f_stats['last']:.3f}"],
               ["单步均值范围", f"{f_stats['min']:.3f}–{f_stats['max']:.3f}"]],
              note="recall_lstm.pt，L=80、批 64；每个时刻先对批和 64 维取平均")
rec.save()
