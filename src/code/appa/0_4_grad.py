"""A.4 梯度：中心差分与 autograd 的误差随步长 eps 变化（f(x) = x³ + 2x）。"""
import torch

from common.fmt import table
from common.rec import Rec


# ANCHOR: grad
def f(x):
    return x ** 3 + 2 * x


def central_diff(x0, eps, dtype):
    x = torch.tensor(x0, dtype=dtype)
    h = torch.tensor(eps, dtype=dtype)
    return ((f(x + h) - f(x - h)) / (2 * h)).item()


def autograd_deriv(x0, dtype):
    x = torch.tensor(x0, dtype=dtype, requires_grad=True)
    y = f(x)
    y.backward()
    return x.grad.item()
# ANCHOR_END: grad


X0 = 1.5
exact = 3 * X0 ** 2 + 2  # 解析导数 f'(1.5) = 8.75
g64 = autograd_deriv(X0, torch.float64)
g32 = autograd_deriv(X0, torch.float32)
print(f"x = {X0}：解析导数 = {exact:.4g}，autograd(float64) = {g64:.4g}，autograd(float32) = {g32:.4g}")

exps = list(range(1, 13))             # 1e-1 到 1e-12
eps_list = [10.0 ** (-k) for k in exps]

err64, err32, cd64_list, cd32_list = [], [], [], []
for eps in eps_list:
    c64 = central_diff(X0, eps, torch.float64)
    c32 = central_diff(X0, eps, torch.float32)
    cd64_list.append(c64)
    cd32_list.append(c32)
    err64.append(abs(c64 - g64) / abs(g64))
    err32.append(abs(c32 - g32) / abs(g32))

# 表格展示关键步长（含 1e-1 到 1e-8 以及 1e-12 坏掉的步长）
show_k = [1, 2, 3, 4, 5, 6, 8, 10, 12]
rows = []
for k in show_k:
    idx = exps.index(k)
    rows.append([
        f"1e-{k}",
        f"{cd64_list[idx]:.4g}",
        f"{err64[idx]:.2e}",
        f"{cd32_list[idx]:.4g}",
        f"{err32[idx]:.2e}",
    ])

cols = ["步长 eps", "float64 差分", "float64 相对误差", "float32 差分", "float32 相对误差"]
align = ["l", "r", "r", "r", "r"]
print(table(cols, rows, align=align))

best64_i = min(range(len(err64)), key=lambda i: err64[i])
best32_i = min(range(len(err32)), key=lambda i: err32[i])
print(f"float64 最小相对误差在 eps=1e-{exps[best64_i]}（{err64[best64_i]:.2e}）；"
      f"float32 在 eps=1e-{exps[best32_i]}（{err32[best32_i]:.2e}）")

# 曲线按 x 升序排列（1e-12 到 1e-1），双对数坐标
xs = list(reversed(eps_list))
rec = Rec(__file__)
rec.curve("grad_error", "中心差分相对误差随步长 eps 的变化",
          [
              {"name": "float64", "x": xs, "y": list(reversed(err64))},
              {"name": "float32", "x": xs, "y": list(reversed(err32))},
          ],
          x={"label": "步长 eps", "log": True},
          y={"label": "相对误差", "log": True},
          note="f(x) = x³ + 2x 在 x = 1.5 处，相对 autograd 导数 8.75 的误差；float64 谷底在 1e-5，float32 在 1e-2")
rec.table("grad", "不同步长下中心差分与 autograd 的误差", cols, rows, align=align,
          note="autograd 在 float64 与 float32 下均给出精确值 8.75；差分值保留 4 位有效数字，微小偏差看相对误差列")
rec.save()
