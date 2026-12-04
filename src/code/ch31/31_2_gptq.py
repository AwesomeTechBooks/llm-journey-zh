"""31.2 GPTQ：用校准数据的逆 Hessian 补偿量化误差（4 位与 3 位，及校准集大小对照）。"""
import torch
import torch.nn as nn

from ch30.quant import quantize_asym
from ch31.quant_llm import (
    apply_rtn,
    clone_linear_weights,
    eval_ppl,
    gptq_quantize_weight,
    poem_chunks,
    restore_linear_weights,
)
from common import fmt, hf, poems
from common.rec import Rec
from common.train import Timer, seed_all

TEST_CHUNKS = 32
CAL_CHUNKS = 128
SMALL_CAL = 16
SEQ_LEN = 512
BATCH = 4


class _StopAfterLayer0(Exception):
    pass


@torch.no_grad()
def capture_layer0_kwargs(model, sample_batch, device):
    """捕获 Qwen3Model 传给第 0 层的确切 kwargs（含 RoPE 位置编码与因果掩码）。"""
    captured = {}

    def pre_hook(mod, args, kwargs):
        for k, v in kwargs.items():
            if k == "position_embeddings" and isinstance(v, tuple):
                captured[k] = tuple(t.detach() for t in v)
            elif isinstance(v, torch.Tensor):
                captured[k] = v.detach()
            elif k == "use_cache":
                captured[k] = False
        raise _StopAfterLayer0()

    h = model.model.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        model(sample_batch.to(device), use_cache=False)
    except _StopAfterLayer0:
        pass
    finally:
        h.remove()
    return captured


@torch.no_grad()
def run_gptq(model, cal_chunks, bits, group_size=128, device="cuda", eval_chunks=None):
    """逐层顺序 GPTQ：在当前层输入上累积 Hessian、按列补偿量化，再把量化后输出传给下一层。"""
    n_cal = cal_chunks.shape[0]
    layer_kw = capture_layer0_kwargs(model, cal_chunks[:BATCH], device)

    # 先算好全部校准块的词嵌入，放在 CPU 节省显存
    hidden = []
    for i in range(0, n_cal, BATCH):
        emb = model.model.embed_tokens(cal_chunks[i : i + BATCH].to(device))
        hidden.append(emb.cpu())

    eval_hidden = None
    if eval_chunks is not None:                                 # 在留出测试块上量单层输出误差
        eval_hidden = [
            model.model.embed_tokens(eval_chunks[i : i + BATCH].to(device)).cpu()
            for i in range(0, eval_chunks.shape[0], BATCH)
        ]
    rtn_errs, gptq_errs = [], []

    for layer in model.model.layers:
        linears = [(name, mod) for name, mod in layer.named_modules() if isinstance(mod, nn.Linear)]
        H = {name: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=device) for name, mod in linears}
        n_tok = {name: 0 for name, _ in linears}

        hooks = []
        for name, mod in linears:
            def make_h(nm):
                def fn(m, inp):
                    x = inp[0].reshape(-1, m.in_features).float()
                    H[nm].addmm_(x.t(), x)                      # 累积 X^T X
                    n_tok[nm] += x.shape[0]
                return fn
            hooks.append(mod.register_forward_pre_hook(make_h(name)))

        for xb in hidden:
            layer(xb.to(device), **layer_kw)
        for h in hooks:
            h.remove()

        # 如需画逐层误差曲线，在留出测试块上对比原始层、RTN 与 GPTQ 的单层输出
        orig_w = {name: mod.weight.detach().clone() for name, mod in linears}
        ref_outs = []
        if eval_hidden is not None:
            for xb in eval_hidden:
                out = layer(xb.to(device), **layer_kw)
                ref_outs.append((out[0] if isinstance(out, tuple) else out).float().cpu())
            for name, mod in linears:
                wq = quantize_asym(orig_w[name].float(), bits=bits, granularity="group", group_size=group_size)
                mod.weight.data.copy_(wq.to(mod.weight.dtype))
            num = den = 0.0
            for xb, yr in zip(eval_hidden, ref_outs):
                out = layer(xb.to(device), **layer_kw)
                yq = (out[0] if isinstance(out, tuple) else out).float().cpu()
                num += (yq - yr).pow(2).sum().item()
                den += yr.pow(2).sum().item()
            rtn_errs.append(100.0 * (num / max(den, 1e-12)) ** 0.5)

        # 用累积的 Hessian 做 Cholesky 分块 GPTQ 量化
        for name, mod in linears:
            H_mean = H[name] / max(1, n_tok[name])
            wq = gptq_quantize_weight(orig_w[name], H_mean, bits=bits, group_size=group_size)
            mod.weight.data.copy_(wq.to(mod.weight.dtype))
        del orig_w, H

        # 用量化后的本层前向推进校准激活到下一层
        next_hidden = []
        for xb in hidden:
            out = layer(xb.to(device), **layer_kw)
            y = out[0] if isinstance(out, tuple) else out
            next_hidden.append(y.cpu())
        hidden = next_hidden

        if eval_hidden is not None:
            next_eval = []
            num = den = 0.0
            for xb, yr in zip(eval_hidden, ref_outs):
                out = layer(xb.to(device), **layer_kw)
                y = out[0] if isinstance(out, tuple) else out
                next_eval.append(y.cpu())
                yf = y.float().cpu()
                num += (yf - yr).pow(2).sum().item()
                den += yr.pow(2).sum().item()
            gptq_errs.append(100.0 * (num / max(den, 1e-12)) ** 0.5)
            eval_hidden = next_eval

    return rtn_errs, gptq_errs


def main():
    seed_all(0)
    device = "cuda"
    with Timer() as total_t:
        tok, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=device)
        test_chunks = poem_chunks(tok, split="test", n_chunks=TEST_CHUNKS, seq_len=SEQ_LEN)
        test_lines = set(poems.lm_text("test").splitlines())
        cal_chunks = poem_chunks(tok, split="train", n_chunks=CAL_CHUNKS, seq_len=SEQ_LEN, exclude_texts=test_lines)
        saved = clone_linear_weights(model)

        rows = []

        # 1. BF16 基线
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        rows.append(("BF16 基线", 16, 0, st["ppl"], st["ppl_std"], 0.0))
        base_ppl = st["ppl"]

        # 2. 4 位 RTN 与 4 位 GPTQ（128 段校准）
        restore_linear_weights(model, saved)
        apply_rtn(model, bits=4, granularity="group", group_size=128, asymmetric=True)
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        rows.append(("RTN 4位", 4, 0, st["ppl"], st["ppl_std"], st["ppl"] - base_ppl))

        restore_linear_weights(model, saved)
        with Timer() as t4:
            rtn4_err, gptq4_err = run_gptq(
                model, cal_chunks, bits=4, group_size=128, device=device, eval_chunks=test_chunks[:8]
            )
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        rows.append(("GPTQ 4位", 4, CAL_CHUNKS, st["ppl"], st["ppl_std"], st["ppl"] - base_ppl))

        # 3. 3 位 RTN、3 位 GPTQ（16 段校准对照）与 3 位 GPTQ（128 段校准）
        restore_linear_weights(model, saved)
        apply_rtn(model, bits=3, granularity="group", group_size=128, asymmetric=True)
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        rows.append(("RTN 3位", 3, 0, st["ppl"], st["ppl_std"], st["ppl"] - base_ppl))

        restore_linear_weights(model, saved)
        run_gptq(model, cal_chunks[:SMALL_CAL], bits=3, group_size=128, device=device, eval_chunks=None)
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        rows.append((f"GPTQ 3位({SMALL_CAL}段)", 3, SMALL_CAL, st["ppl"], st["ppl_std"], st["ppl"] - base_ppl))

        restore_linear_weights(model, saved)
        with Timer() as t3:
            rtn3_err, gptq3_err = run_gptq(
                model, cal_chunks, bits=3, group_size=128, device=device, eval_chunks=test_chunks[:8]
            )
        st = eval_ppl(model, test_chunks, batch_size=BATCH, device=device)
        rows.append((f"GPTQ 3位({CAL_CHUNKS}段)", 3, CAL_CHUNKS, st["ppl"], st["ppl_std"], st["ppl"] - base_ppl))

    print(f"Qwen3-0.6B GPTQ 对照（group=128 非对称，评测 {TEST_CHUNKS}×{SEQ_LEN}，校准自训练集去重）：")
    print(fmt.table(
        ["方法", "位宽", "校准段数", "困惑度", "块标准差", "较BF16增量"],
        [[m, b, c, f"{p:.2f}", f"±{sd:.2f}", f"{dp:+.2f}"] for m, b, c, p, sd, dp in rows],
    ))
    print(
        f"\n28 层单层输出相对 L2 误差均值（8 段留出测试块）："
        f"RTN 4位 {sum(rtn4_err)/len(rtn4_err):.2f}% -> GPTQ 4位 {sum(gptq4_err)/len(gptq4_err):.2f}%；"
        f"RTN 3位 {sum(rtn3_err)/len(rtn3_err):.2f}% -> GPTQ 3位 {sum(gptq3_err)/len(gptq3_err):.2f}%"
    )
    print(f"GPTQ 4位量化耗时：{t4.seconds:.1f}s，3位耗时：{t3.seconds:.1f}s，总耗时：{total_t.seconds:.1f}s")

    rec = Rec(__file__)
    use_log = max(r[3] for r in rows) > base_ppl * 4
    rec.bar(
        "gptq",
        "RTN 与 GPTQ 在 4 位、3 位下的困惑度",
        categories=[r[0] for r in rows],
        series=[{"name": "困惑度", "values": [r[3] for r in rows]}],
        y={"label": "困惑度（越低越好）", "log": use_log, "min": None if use_log else 0},
        note=f"group=128 非对称量化，留出唐诗 {TEST_CHUNKS}×{SEQ_LEN}；GPTQ 校准集取自训练集",
    )
    layers_x = list(range(len(rtn4_err)))
    rec.curve(
        "layer_err",
        "28 层逐层输出相对 L2 误差：RTN vs GPTQ",
        series=[
            {"name": "RTN 3位", "x": layers_x, "y": rtn3_err},
            {"name": "GPTQ 3位", "x": layers_x, "y": gptq3_err},
            {"name": "RTN 4位", "x": layers_x, "y": rtn4_err},
            {"name": "GPTQ 4位", "x": layers_x, "y": gptq4_err},
        ],
        x={"label": "解码层序号"},
        y={"label": "单层输出相对 L2 误差（%）", "min": 0},
        note="在 8 段留出测试块上，每一层用相同输入激活对比 RTN 与 GPTQ 的单层输出偏差",
    )
    rec.save()


if __name__ == "__main__":
    main()
