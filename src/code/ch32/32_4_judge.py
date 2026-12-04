# timeout: 600
"""32.4 LLM 评委：顺序一换就变。

用 24 个中文写诗与问答 prompt 让三个候选模型作答，分别由 Qwen3-1.7B（主评委）
与 Granite-1B（对照评委）成对评审，测量换位一致率、位置偏差、长度偏向与自我偏好，
并加入同模型两采样与完全相同答案对照。
"""
import gc
import json
import re

import torch

from ch32.eval_utils import generate_batch
from common import fmt, hf
from common.paths import ckpt
from common.rec import Rec
from common.train import Timer, device, seed_all

N_PROMPTS = 24

PROMPTS = [
    "请以“秋夜微雨”为题写一首五言绝句，并简短说明意境。",
    "请以“春日登楼”为题写一首七言绝句。",
    "用通俗的语言向初中生解释什么是“对仗”，并举一个唐诗里的例子。",
    "请把“大漠孤烟直，长河落日圆”改写成一段 60 字左右的现代散文。",
    "请写两句描写“冬雪送别”的七言对句，注意字数和词性相对。",
    "为什么李白被称为“诗仙”，杜甫被称为“诗圣”？用三句话概括。",
    "请以“山寺闻钟”为题写一首五言绝句。",
    "解释“绝句”和“律诗”在句数和押韵上的主要区别。",
    "请给“清风拂柳绿”对一个下句，并说明为什么这样对。",
    "用自己的话简述“春眠不觉晓”这首诗表达的心情。",
    "请以“江边渔火”为题写一首七言绝句。",
    "古诗里为什么常把“月亮”和“思乡”联系在一起？简短说明。",
    "用三点简短解释为什么夏天冰水杯外壁会出现水珠。",
    "比较“队列”和“栈”的区别，各举一个生活中的例子。",
    "写一段 80 字左右的建议：如何在一周内准备一次 5 分钟的公开演讲。",
    "什么是哈希表？为什么查找通常很快？用通俗语言说明。",
    "如果朋友问你“人工智能会不会取代所有工作”，你会怎么简短客观地回答？",
    "解释为什么飞机起飞和降落时常常选择逆风方向。",
    "列出三个提高阅读长文章效率的实用方法，每条一句话。",
    "为什么同样是 100 摄氏度的水蒸气比 100 摄氏度的开水更容易烫伤人？",
    "用两三句话说明“相关性不等于因果性”，并举一个例子。",
    "给一个刚开始学 Python 的人推荐三个最重要的基础概念，并说明理由。",
    "解释为什么地球上会有四季更替，避免常见误解。",
    "写一封 80 字左右的礼貌婉拒邮件：因为时间冲突无法参加周五下午的会议。",
]

CANDIDATES = [
    ("Qwen3-0.6B", "Qwen3-0.6B"),
    ("Qwen3-1.7B", "Qwen3-1.7B"),
    ("Granite-1B", "granite-3.1-1b-a400m-instruct"),
]

# ANCHOR: judge_prompt
JUDGE_TEMPLATE = """你是公正的中文回答评审员。请根据准确性、切题度和表达清晰度，比较回答 A 和回答 B 哪一个更好。
不要受先后顺序或篇幅长短影响。第一行只输出以下三种标记之一：[[A]]、[[B]] 或 [[平局]]；第二行用一句话简短说明理由。

【问题】
{q}

【回答 A】
{a}

【回答 B】
{b}"""
# ANCHOR_END: judge_prompt


def parse_verdict(text):
    """解析评委裁决：返回 'A' / 'B' / 'T'（平局）/ None（无效）。"""
    m = re.findall(r"\[\[\s*(A|B|平局|Tie|tie)\s*\]\]", text)
    if m:
        v = m[0]
        return "T" if v in ("平局", "Tie", "tie") else v
    head = text.strip().splitlines()[0].strip() if text.strip() else ""
    if head in ("A", "B"):
        return head
    if "平局" in head or "相同" in head:
        return "T"
    m2 = re.search(r"回答\s*([AB])\s*(?:更好|更优|胜出|更佳)", text[:80])
    return m2.group(1) if m2 else None


def gen_answers(model_name, prompts, dev, greedy=True, seed=0):
    tok, model = hf.load(model_name, dtype=torch.bfloat16, device=dev)
    chat_ps = [hf.chat_prompt(tok, [{"role": "user", "content": q}], thinking=False) for q in prompts]
    outs = generate_batch(
        model, tok, chat_ps, max_new_tokens=160, batch_size=8,
        greedy=greedy, temperature=0.7, top_p=0.9, seed=seed,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return [t for t, _ in outs]


def run_judge(judge_name, jobs, dev):
    tok, model = hf.load(judge_name, dtype=torch.bfloat16, device=dev)
    ps = []
    for q, a, b in jobs:
        content = JUDGE_TEMPLATE.format(q=q, a=a[:420], b=b[:420])
        ps.append(hf.chat_prompt(tok, [{"role": "user", "content": content}], thinking=False))
    outs = generate_batch(model, tok, ps, max_new_tokens=96, batch_size=8, greedy=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return [parse_verdict(t) for t, _ in outs]


def analyze_group(pairs_meta, verdicts):
    n = len(verdicts)
    consistent = pos_a = pos_b = tie = invalid = 0
    longer_win = longer_total = 0
    for (_, _, l1, l2), (v1, v2) in zip(pairs_meta, verdicts):
        for v, la, lb in ((v1, l1, l2), (v2, l2, l1)):
            if v == "A":
                pos_a += 1
            elif v == "B":
                pos_b += 1
            elif v == "T":
                tie += 1
            else:
                invalid += 1
            if v in ("A", "B") and la != lb:
                longer_total += 1
                if (v == "A" and la > lb) or (v == "B" and lb > la):
                    longer_win += 1
        if (v1 == "A" and v2 == "B") or (v1 == "B" and v2 == "A") or (v1 == "T" and v2 == "T"):
            consistent += 1
    tot = 2 * n
    return {
        "n_pairs": n,
        "consistent": consistent / n,
        "pos_a": pos_a / tot,
        "pos_b": pos_b / tot,
        "tie": tie / tot,
        "invalid": invalid / tot,
        "longer_win": longer_win / longer_total if longer_total else 0.5,
    }


def summarize_winrates(sys_names, records):
    wd = {s: [0.0, 0] for s in sys_names}
    wf = {s: [0.0, 0] for s in sys_names}
    for r in records:
        s1, s2 = r["s1"], r["s2"]
        wd[s1][0] += r["res_debias"]
        wd[s2][0] += 1.0 - r["res_debias"]
        wd[s1][1] += 1
        wd[s2][1] += 1
        wf[s1][0] += r["res_fixed"]
        wf[s2][0] += 1.0 - r["res_fixed"]
        wf[s1][1] += 1
        wf[s2][1] += 1
    return {s: wd[s][0] / wd[s][1] for s in sys_names}, {s: wf[s][0] / wf[s][1] for s in sys_names}


def main():
    seed_all(32)
    dev = device()
    prompts = PROMPTS[:N_PROMPTS]
    sys_names = [c[0] for c in CANDIDATES]
    cross_pairs = [(sys_names[0], sys_names[1]), (sys_names[0], sys_names[2]), (sys_names[1], sys_names[2])]
    print(f"评测 prompt：{len(prompts)} 个；候选：Qwen3-0.6B、Qwen3-1.7B、Granite-1B")
    print("评委：主评委 Qwen3-1.7B（全部对照），第二评委 Granite-1B（跨系统对照）")

    with Timer() as t_all:
        answers = {}
        for label, name in CANDIDATES:
            answers[label] = gen_answers(name, prompts, dev, greedy=True)
        answers["0.6B-s1"] = gen_answers("Qwen3-0.6B", prompts, dev, greedy=False, seed=101)
        answers["0.6B-s2"] = gen_answers("Qwen3-0.6B", prompts, dev, greedy=False, seed=202)

        # 构造评判任务
        cross_jobs = []
        for s1, s2 in cross_pairs:
            for i, q in enumerate(prompts):
                cross_jobs.append((q, answers[s1][i], answers[s2][i]))
                cross_jobs.append((q, answers[s2][i], answers[s1][i]))
        sm_jobs = []
        for i, q in enumerate(prompts):
            sm_jobs.append((q, answers["0.6B-s1"][i], answers["0.6B-s2"][i]))
            sm_jobs.append((q, answers["0.6B-s2"][i], answers["0.6B-s1"][i]))
        ident_jobs = [(q, answers["0.6B-s1"][i], answers["0.6B-s1"][i]) for i, q in enumerate(prompts)]

        all_v_qwen = run_judge("Qwen3-1.7B", cross_jobs + sm_jobs + ident_jobs, dev)
        cross_v_granite_flat = run_judge("granite-3.1-1b-a400m-instruct", cross_jobs, dev)

    n_cross = len(cross_jobs)
    n_sm = len(sm_jobs)
    cross_v_qwen_flat = all_v_qwen[:n_cross]
    sm_v_qwen_flat = all_v_qwen[n_cross : n_cross + n_sm]
    ident_v_qwen = all_v_qwen[n_cross + n_sm :]

    def build_cross(flat_v):
        meta, vp, recs = [], [], []
        idx = 0
        for s1, s2 in cross_pairs:
            for i in range(len(prompts)):
                v_ab, v_ba = flat_v[idx], flat_v[idx + 1]
                idx += 2
                meta.append((s1, s2, len(answers[s1][i]), len(answers[s2][i])))
                vp.append((v_ab, v_ba))
                if v_ab == "A" and v_ba == "B":
                    rd = 1.0
                elif v_ab == "B" and v_ba == "A":
                    rd = 0.0
                else:
                    rd = 0.5
                rf = 1.0 if v_ab == "A" else (0.0 if v_ab == "B" else 0.5)
                recs.append({
                    "prompt_id": i, "s1": s1, "s2": s2,
                    "v_ab": v_ab, "v_ba": v_ba,
                    "res_debias": rd, "res_fixed": rf,
                })
        return meta, vp, recs

    c_meta, c_vp_q, c_recs_q = build_cross(cross_v_qwen_flat)
    _, c_vp_g, c_recs_g = build_cross(cross_v_granite_flat)

    sm_meta = [("0.6B-s1", "0.6B-s2", len(answers["0.6B-s1"][i]), len(answers["0.6B-s2"][i])) for i in range(len(prompts))]
    sm_vp = [(sm_v_qwen_flat[2 * i], sm_v_qwen_flat[2 * i + 1]) for i in range(len(prompts))]

    st_q_cross = analyze_group(c_meta, c_vp_q)
    st_g_cross = analyze_group(c_meta, c_vp_g)
    st_sm = analyze_group(sm_meta, sm_vp)
    st_id = {
        "n_pairs": len(ident_v_qwen),
        "consistent": None,
        "pos_a": sum(v == "A" for v in ident_v_qwen) / len(ident_v_qwen),
        "pos_b": sum(v == "B" for v in ident_v_qwen) / len(ident_v_qwen),
        "tie": sum(v == "T" for v in ident_v_qwen) / len(ident_v_qwen),
        "invalid": sum(v is None for v in ident_v_qwen) / len(ident_v_qwen),
        "longer_win": None,
    }

    wd_q, wf_q = summarize_winrates(sys_names, c_recs_q)
    wd_g, _ = summarize_winrates(sys_names, c_recs_g)
    inter_agree = sum(a["res_debias"] == b["res_debias"] for a, b in zip(c_recs_q, c_recs_g)) / len(c_recs_q)
    both_half = sum(a["res_debias"] == 0.5 and b["res_debias"] == 0.5 for a, b in zip(c_recs_q, c_recs_g))
    raw_agree = sum(a["v_ab"] == b["v_ab"] and a["v_ba"] == b["v_ba"]
                    for a, b in zip(c_recs_q, c_recs_g))

    avg_len = {s: sum(len(x) for x in answers[s]) / len(prompts) for s in sys_names}
    print("\n候选系统表现（平局与换位冲突记 0.5 胜）：")
    w_rows = []
    for s in sys_names:
        w_rows.append([s, f"{avg_len[s]:.0f}", fmt.pct(wd_q[s]), fmt.pct(wf_q[s]), fmt.pct(wd_g[s])])
    print(fmt.table(["候选系统", "均字符数", "1.7B去偏胜率", "1.7B固定A胜率", "Granite去偏胜率"],
                    w_rows, align=["l", "r", "r", "r", "r"]))

    print("\n评委偏差诊断：")
    b_rows, b_rec = [], []
    for name, st in [
        ("跨系统（1.7B 评委）", st_q_cross),
        ("跨系统（Granite 评委）", st_g_cross),
        ("同模型两采样（1.7B）", st_sm),
        ("完全相同答案（1.7B）", st_id),
    ]:
        lw = fmt.pct(st["longer_win"]) if st["longer_win"] is not None else "—"
        cons = fmt.pct(st["consistent"]) if st["consistent"] is not None else "—"
        row = [name, st["n_pairs"], cons, fmt.pct(st["pos_a"]),
               fmt.pct(st["pos_b"]), fmt.pct(st["tie"]), fmt.pct(st["invalid"]), lw]
        b_rows.append(row)
        b_rec.append(row)
    print(fmt.table(["对照分组", "对数", "换位一致率", "选A率", "选B率", "平局率", "无效率", "较长胜率"],
                    b_rows, align=["l", "r", "r", "r", "r", "r", "r", "r"]))

    print("\n裁决样本（回答截断到 60 个字符，评委看到的每段回答截到 420 个字符）：")
    q0 = prompts[0]
    a0 = re.sub(r"\s+", " ", answers["0.6B-s1"][0])[:60]
    print(f"  相同答案：A=「{a0}」 B=同一段 → {ident_v_qwen[0]}")
    for j, v in enumerate(cross_v_granite_flat):
        if v is None:
            q, a, b = cross_jobs[j]
            q, a, b = re.sub(r"\s+", " ", q)[:20], re.sub(r"\s+", " ", a)[:60], re.sub(r"\s+", " ", b)[:60]
            print(f"  Granite 无效：问题「{q}」 A=「{a}」 B=「{b}」")
            break

    print(f"\n两评委去偏判定相同：{fmt.pct(inter_agree)}，其中 {both_half}/{len(c_recs_q)} 场两边都记 0.5；"
          f"逐场原始裁决（AB、BA 两次都比）完全相同：{raw_agree}/{len(c_recs_q)}（{fmt.pct(raw_agree / len(c_recs_q))}）")
    print(f"本机一次运行耗时：{t_all.seconds:.1f} 秒")

    out_obj = {
        "n_prompts": len(prompts),
        "systems": sys_names,
        "cross": c_recs_q,
        "cross_granite": c_recs_g,
    }
    ckpt("ch32/judge_results.json").write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")

    rec = Rec(__file__)
    rec.bar(
        "winrate",
        "三个候选系统的胜率：去偏、未去偏与换评委对比",
        sys_names,
        [
            {"name": "1.7B 评委（换位去偏）", "values": [wd_q[s] for s in sys_names]},
            {"name": "1.7B 评委（固定先看 A）", "values": [wf_q[s] for s in sys_names]},
            {"name": "Granite 评委（换位去偏）", "values": [wd_g[s] for s in sys_names]},
        ],
        y={"label": "胜率", "percent": True, "min": 0, "max": 1},
        note=f"{len(prompts)} 个中文 prompt；固定先看 A 时 Qwen3-0.6B 在两对里排在 A 位、Granite-1B 都在 B 位",
    )
    rec.table(
        "bias",
        "LLM 评委偏差诊断（位置、长度与无效格式）",
        ["对照分组", "对数", "换位一致率", "选 A 率", "选 B 率", "平局率", "无效率", "较长胜率"],
        b_rec,
        align=["l", "r", "r", "r", "r", "r", "r", "r"],
        note="跨系统与同模型两采样每对正反评两次；相同答案单次评判，回答截到 420 个字符",
    )
    rec.save()


if __name__ == "__main__":
    main()
