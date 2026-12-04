# needs: ch14/14_1_sizes
"""对 14_1_sizes 的六个实测点拟合幂律（纯幂律与带不可约下界版本）。"""
import json
import math

from common.fmt import table
from common.paths import ckpt
from common.rec import Rec

data = json.loads(ckpt("ch14/sizes.json").read_text(encoding="utf-8"))
models = data["models"]
xs_total = [m["n_total"] for m in models]
xs_non = [m["n_non_emb"] for m in models]
ys = [m["best_val"] for m in models]


# ANCHOR: fit_powerlaw
def fit_log_linear(xs, ys):
    """在双对数坐标上做最小二乘：log(y) = a - alpha * log(x)。"""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    den = sum((x - mx) ** 2 for x in lx)
    alpha = -num / den
    a = my + alpha * mx
    preds = [math.exp(a - alpha * x) for x in lx]
    mean_y = sum(ys) / len(ys)
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rmse = math.sqrt(ss_res / len(ys))
    return {"a": a, "A": math.exp(a), "alpha": alpha, "E": 0.0, "r2": r2, "rmse": rmse, "preds": preds}
# ANCHOR_END: fit_powerlaw


def fit_with_floor(xs, ys, grid=2000):
    """拟合 L(N) = E + A * N^(-alpha)：网格搜索下界 E，内部对 log(L - E) 做线性回归。"""
    best = None
    hi = min(ys) - 0.05
    for i in range(1, grid):
        e = hi * i / grid
        shifted = [y - e for y in ys]
        res = fit_log_linear(xs, shifted)
        if res["alpha"] <= 0:
            continue
        preds = [e + p for p in res["preds"]]
        rmse = math.sqrt(sum((y - p) ** 2 for y, p in zip(ys, preds)) / len(ys))
        my = sum(ys) / len(ys)
        ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
        ss_tot = sum((y - my) ** 2 for y in ys)
        r2_lin = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        if best is None or rmse < best["rmse"]:
            best = {"A": res["A"], "alpha": res["alpha"], "E": e,
                    "r2": r2_lin, "rmse": rmse, "preds": preds}
    return best


fit_total = fit_log_linear(xs_total, ys)
fit_non = fit_log_linear(xs_non, ys)
fit_floor = fit_with_floor(xs_non, ys)

rows = [
    ["纯幂律", "总参数", f"{fit_total['alpha']:.3f}", "0",
     f"{fit_total['r2']:.3f}", f"{fit_total['rmse']:.3f}"],
    ["纯幂律", "非嵌入", f"{fit_non['alpha']:.3f}", "0",
     f"{fit_non['r2']:.3f}", f"{fit_non['rmse']:.3f}"],
    ["带下界", "非嵌入", f"{fit_floor['alpha']:.3f}", f"{fit_floor['E']:.3f}",
     f"{fit_floor['r2']:.3f}", f"{fit_floor['rmse']:.3f}"],
]
cols = ["形式", "参数", "α", "E", "R²", "RMSE"]
print("六个尺寸的幂律拟合结果：")
print(table(cols, rows, align=["l", "l", "r", "r", "r", "r"]))

print("\n逐点对照（非嵌入参数）：")
pt_rows = []
for m, p1, p2 in zip(models, fit_non["preds"], fit_floor["preds"]):
    pt_rows.append([m["name"], f"{m['n_non_emb'] / 1e6:.2f}M",
                    round(m["best_val"], 3), round(p1, 3), round(p2, 3)])
print(table(["尺寸", "非嵌入", "实测验证", "纯幂律", "带下界"], pt_rows, align=["l", "r", "r", "r", "r"]))

# 生成平滑拟合曲线（30 个对数等距点）
lo, hi = math.log(min(xs_non)), math.log(max(xs_non))
grid_x = [math.exp(lo + (hi - lo) * i / 29) for i in range(30)]
pure_y = [fit_non["A"] * (x ** (-fit_non["alpha"])) for x in grid_x]
floor_y = [fit_floor["E"] + fit_floor["A"] * (x ** (-fit_floor["alpha"])) for x in grid_x]

rec = Rec(__file__)
rec.curve("fit", "非嵌入参数与验证损失的幂律拟合",
          [{"name": "实测（6 尺寸）", "x": xs_non, "y": ys},
           {"name": f"纯幂律 α={fit_non['alpha']:.3f}", "x": grid_x, "y": pure_y},
           {"name": f"带下界 E={fit_floor['E']:.2f}", "x": grid_x, "y": floor_y}],
          x={"label": "非嵌入参数量", "log": True},
          y={"label": "最佳验证损失（nat/字）", "log": False, "min": 4.4, "max": 5.4},
          note="横轴为对数刻度，纵轴局部放大以便对照 6 个点与两种拟合的残差")
rec.table("table", "三种幂律拟合的参数与误差", cols, rows,
          align=["l", "l", "r", "r", "r", "r"],
          note="纯幂律为 L=A·N^-α（固定 E=0），带下界为 L=E+A·N^-α；R² 与 RMSE(nat) 均按原损失空间计算")
rec.save()
