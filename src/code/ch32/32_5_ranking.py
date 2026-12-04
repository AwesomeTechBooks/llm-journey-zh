# needs: ch32/32_2_bench
# needs: ch32/32_4_judge
"""32.5 排名和误差棒。

读取 32.4 的跨系统胜负表拟合 Bradley-Terry 模型，按 prompt 做 1000 次 bootstrap
估计分数与排名置信区间；再对 32.2 的基准准确率做 bootstrap 与二项误差对照。
"""
import json
import math
import random

from common import fmt
from common.paths import ckpt
from common.rec import Rec
from common.train import seed_all

N_BOOT = 1000


# ANCHOR: bradley_terry
def fit_bt(n_sys, pairs, reg=0.1, steps=200):
    """用 MM 迭代求 Bradley-Terry 对数强度 s_i（带轻量先验 reg 防全胜发散）。
    pairs: [(i, j, score_i), ...]，score_i ∈ {0, 0.5, 1}。返回中心化后的分数列表。"""
    p = [1.0] * n_sys
    wins = [0.0] * n_sys
    n_ij = [[0.0] * n_sys for _ in range(n_sys)]
    for i, j, w in pairs:
        wins[i] += w
        wins[j] += 1.0 - w
        n_ij[i][j] += 1.0
        n_ij[j][i] += 1.0
    for _ in range(steps):
        new_p = []
        for i in range(n_sys):
            denom = sum(n_ij[i][j] / (p[i] + p[j]) for j in range(n_sys) if j != i and n_ij[i][j] > 0)
            new_p.append((wins[i] + reg) / (denom + 2 * reg / (p[i] + 1.0)))
        gm = math.exp(sum(math.log(x) for x in new_p) / n_sys)
        p = [x / gm for x in new_p]
    return [math.log(x) for x in p]
# ANCHOR_END: bradley_terry


def quantile(vals, q):
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def bt_to_elo(s):
    return 1000.0 + 400.0 / math.log(10.0) * s


def boot_acc(bits, n_boot=N_BOOT, seed=32):
    rng = random.Random(seed)
    n = len(bits)
    p = sum(bits) / n
    means = [sum(bits[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    se = math.sqrt(p * (1.0 - p) / n)
    return p, quantile(means, 0.025), quantile(means, 0.975), 1.96 * se


def boot_paired_diff(bits_a, bits_b, n_boot=N_BOOT, seed=32):
    rng = random.Random(seed)
    n = len(bits_a)
    diff = (sum(bits_a) - sum(bits_b)) / n
    diffs = []
    for _ in range(n_boot):
        d = sum(bits_a[k] - bits_b[k] for k in (rng.randrange(n) for _ in range(n))) / n
        diffs.append(d)
    return diff, quantile(diffs, 0.025), quantile(diffs, 0.975)


def main():
    seed_all(32)
    jdata = json.loads(ckpt("ch32/judge_results.json").read_text(encoding="utf-8"))
    bdata = json.loads(ckpt("ch32/bench_results.json").read_text(encoding="utf-8"))

    systems = jdata["systems"]
    idx_of = {s: i for i, s in enumerate(systems)}
    n_prompts = jdata["n_prompts"]

    by_prompt = [[] for _ in range(n_prompts)]
    for r in jdata["cross"]:
        by_prompt[r["prompt_id"]].append((idx_of[r["s1"]], idx_of[r["s2"]], r["res_debias"]))

    all_pairs = [x for g in by_prompt for x in g]
    bt_full = fit_bt(len(systems), all_pairs)
    decisive_pairs = [(i, j, w) for i, j, w in all_pairs if w in (0.0, 1.0)]
    bt_decisive = fit_bt(len(systems), decisive_pairs)

    # 计算每个系统的直接胜率
    wins = [0.0] * len(systems)
    games = [0] * len(systems)
    for i, j, w in all_pairs:
        wins[i] += w
        wins[j] += 1.0 - w
        games[i] += 1
        games[j] += 1
    win_rates = [wins[i] / games[i] for i in range(len(systems))]

    # 按 prompt 重采样做 1000 次 bootstrap
    rng = random.Random(32)
    boot_bt = [[] for _ in systems]
    boot_elo = [[] for _ in systems]
    rank1_cnt = [0] * len(systems)
    pair_diffs = {(i, j): [] for i in range(len(systems)) for j in range(i + 1, len(systems))}

    for _ in range(N_BOOT):
        sample_pairs = []
        for _ in range(n_prompts):
            sample_pairs.extend(by_prompt[rng.randrange(n_prompts)])
        s = fit_bt(len(systems), sample_pairs)
        best = max(range(len(systems)), key=lambda k: s[k])
        rank1_cnt[best] += 1
        for k in range(len(systems)):
            boot_bt[k].append(s[k])
            boot_elo[k].append(bt_to_elo(s[k]))
        for i, j in pair_diffs:
            pair_diffs[(i, j)].append(s[i] - s[j])

    order = sorted(range(len(systems)), key=lambda k: -bt_full[k])
    print(f"Bradley-Terry 排名（跨系统 {len(all_pairs)} 场，按 {n_prompts} 个 prompt 做 {N_BOOT} 次 bootstrap）：")
    r_rows, r_rec = [], []
    for rk, k in enumerate(order, 1):
        lo, hi = quantile(boot_bt[k], 0.025), quantile(boot_bt[k], 0.975)
        elo_m = bt_to_elo(bt_full[k])
        elo_lo, elo_hi = quantile(boot_elo[k], 0.025), quantile(boot_elo[k], 0.975)
        r_rows.append([
            rk, systems[k], fmt.pct(win_rates[k]),
            f"{bt_full[k]:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]",
            f"{elo_m:.0f} [{elo_lo:.0f}, {elo_hi:.0f}]",
            fmt.pct(rank1_cnt[k] / N_BOOT),
        ])
        r_rec.append([
            rk, systems[k], fmt.pct(win_rates[k]),
            f"{bt_full[k]:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]",
            f"{elo_m:.0f}", fmt.pct(rank1_cnt[k] / N_BOOT),
        ])
    print(fmt.table(["名次", "系统", "胜率", "BT 分", "BT 95% 区间", "Elo 95% 区间", "排第1概率"],
                    r_rows, align=["r", "l", "r", "r", "r", "r", "r"]))

    print(f"\n平局收缩：{len(all_pairs)} 场里 {len(all_pairs) - len(decisive_pairs)} 场记 0.5。只喂 {len(decisive_pairs)} 场分胜负的对局，BT 分为 "
          + "、".join(f"{systems[k]} {bt_decisive[k]:+.2f}" for k in range(len(systems)))
          + "；含 0.5 的拟合收缩到 "
          + "、".join(f"{systems[k]} {bt_full[k]:+.2f}" for k in range(len(systems))) + "。")

    print("\n系统两两 BT 分数差（95% 区间不跨 0 才算可分辨）：")
    for (i, j), ds in pair_diffs.items():
        d0 = bt_full[i] - bt_full[j]
        lo, hi = quantile(ds, 0.025), quantile(ds, 0.975)
        sig = "可分辨" if lo > 0 or hi < 0 else "区间跨 0"
        print(f"  {systems[i]} − {systems[j]}：{d0:+.2f}，95% CI [{lo:+.2f}, {hi:+.2f}]（{sig}）")

    # 32.2 基准准确率的 95% 区间
    print(f"\n32.2 基准测试准确率的 95% 置信区间（{N_BOOT} 次 bootstrap vs 二项近似 ±1.96·SE）：")
    acc_specs = [
        ("GAOKAO 原序", "Base 5-shot", "base_5shot"),
        ("GAOKAO 打乱", "Base 5-shot", "base_5shot_shuf"),
        ("GAOKAO 全挪A", "Base 5-shot", "base_5shot_alla"),
        ("GAOKAO 原序", "对话 0-shot", "inst_0shot"),
        ("GAOKAO 打乱", "对话 0-shot", "inst_0shot_shuf"),
        ("GAOKAO 全挪A", "对话 0-shot", "inst_0shot_alla"),
        ("GAOKAO 原序", "NF4 0-shot", "nf4_0shot"),
        ("GSM8K 数学", "Base 4-shot", "base_gsm"),
        ("GSM8K 数学", "对话 0-shot", "inst_gsm"),
        ("GSM8K 数学", "NF4 0-shot", "nf4_gsm"),
    ]
    a_rows, a_rec = [], []
    for task, label, key in acc_specs:
        bits = bdata[key]["correct"]
        p, lo, hi, half = boot_acc(bits)
        row = [task, label, len(bits), fmt.pct(p), f"[{fmt.pct(lo)}, {fmt.pct(hi)}]", f"±{fmt.pct(half)}"]
        a_rows.append(row)
        a_rec.append(row)
    print(fmt.table(["评测项", "模型与协议", "题数 n", "准确率", "Bootstrap 95% CI", "二项近似半宽"],
                    a_rows, align=["l", "l", "r", "r", "r", "r"]))

    # 配对差值检验
    print("\n配对 bootstrap 差值检验（同一批题目逐题求差）：")
    for name, ka, kb in [
        ("GAOKAO：Instruct − Base", "inst_0shot", "base_5shot"),
        ("GAOKAO Base：打乱 − 原序", "base_5shot_shuf", "base_5shot"),
        ("GAOKAO Instruct：打乱 − 原序", "inst_0shot_shuf", "inst_0shot"),
        ("GAOKAO：NF4 − bf16", "nf4_0shot", "inst_0shot"),
        ("GAOKAO Base：全挪A − 原序", "base_5shot_alla", "base_5shot"),
        ("GAOKAO Instruct：全挪A − 原序", "inst_0shot_alla", "inst_0shot"),
        ("GSM8K：NF4 − bf16", "nf4_gsm", "inst_gsm"),
    ]:
        d, lo, hi = boot_paired_diff(bdata[ka]["correct"], bdata[kb]["correct"])
        sig = "不跨 0" if lo > 0 or hi < 0 else "跨 0"
        print(f"  {name}：{d * 100:+.1f} pp，95% CI [{lo * 100:+.1f}, {hi * 100:+.1f}] pp（{sig}）")

    # BT 预测胜率（对比实测胜率）
    pred_wr = []
    for i in range(len(systems)):
        ps = [1.0 / (1.0 + math.exp(-(bt_full[i] - bt_full[j]))) for j in range(len(systems)) if j != i]
        pred_wr.append(sum(ps) / len(ps))

    rec = Rec(__file__)
    rec.bar(
        "winrate",
        "跨系统实测胜率与 Bradley-Terry 拟合胜率",
        [systems[k] for k in order],
        [
            {"name": "实测胜率（换位去偏）", "values": [win_rates[k] for k in order]},
            {"name": "BT 模型拟合胜率", "values": [pred_wr[k] for k in order]},
        ],
        y={"label": "胜率", "percent": True, "min": 0, "max": 1},
        note=f"仅用跨系统 {len(all_pairs)} 场对局（{n_prompts} 个 prompt）；按 BT 得分从高到低排",
    )
    rec.table(
        "rank",
        "Bradley-Terry 排名与 95% 置信区间",
        ["名次", "系统", "实测胜率", "BT 分数", "BT 95% 区间", "Elo 等价分", "排第 1 概率"],
        r_rec,
        align=["r", "l", "r", "r", "r", "r", "r"],
        note=f"按 {n_prompts} 个 prompt 重采样 {N_BOOT} 次；区间为 2.5–97.5 百分位",
    )
    rec.table(
        "acc_ci",
        "32.2 基准准确率的样本量与 95% 置信区间",
        ["评测项", "模型与协议", "题数 n", "准确率", "Bootstrap 95% CI", "二项近似半宽"],
        a_rec,
        align=["l", "l", "r", "r", "r", "r"],
        note="按题 bootstrap 1000 次；二项近似按 ±1.96·SE 计算",
    )
    rec.save()


if __name__ == "__main__":
    main()
