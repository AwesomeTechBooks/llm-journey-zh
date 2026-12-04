"""31.1 RTN（最近舍入）权重量化：8/4/3 位、分组大小、显存拆账与 1.7B 抽样层误差。"""
import gc

import torch

from ch30.quant import quantize_asym
from ch31.quant_llm import (
    apply_rtn,
    clone_linear_weights,
    eval_ppl,
    poem_chunks,
    restore_linear_weights,
    weight_memory_breakdown,
)
from common import fmt, hf
from common.rec import Rec
from common.train import Timer, seed_all

TEST_CHUNKS = 32
SEQ_LEN = 512
SAMPLE_LAYERS_17B = (0, 9, 18, 27)


@torch.no_grad()
def eval_17b_sampled_layers(device):
    """在 Qwen3-1.7B 上只量化抽样 4 层，统计这 4 层的平均单层输出相对 L2 误差（不算全模型困惑度）。"""
    tok, model = hf.load("Qwen3-1.7B", dtype=torch.bfloat16, device=device)
    chunks = poem_chunks(tok, split="test", n_chunks=8, seq_len=SEQ_LEN)

    # 一次前向抓出 4 个抽样层的输入、参数与原始参考输出
    layer_io = {}
    hooks = []
    for idx in SAMPLE_LAYERS_17B:
        def make_hook(li):
            def fn(mod, args, kwargs, out):
                x = args[0].detach().cpu()
                y = (out[0] if isinstance(out, tuple) else out).detach().cpu()
                if li not in layer_io:
                    layer_io[li] = {"x": [], "y": [], "kw": {}}
                    for k, v in kwargs.items():
                        if k == "position_embeddings" and isinstance(v, tuple):
                            layer_io[li]["kw"][k] = tuple(t.detach().cpu() for t in v)
                        elif isinstance(v, torch.Tensor):
                            layer_io[li]["kw"][k] = v.detach().cpu()
                        elif k in ("use_cache",):
                            layer_io[li]["kw"][k] = False
                layer_io[li]["x"].append(x)
                layer_io[li]["y"].append(y)
            return fn
        hooks.append(model.model.layers[idx].register_forward_hook(make_hook(idx), with_kwargs=True))

    for i in range(0, chunks.shape[0], 2):
        model(chunks[i : i + 2].to(device), use_cache=False)
    for h in hooks:
        h.remove()

    # 备份 4 层原始权重，按不同设置逐一做 RTN 并算单层输出相对 L2 误差
    saved = {
        (idx, name): mod.weight.detach().cpu().clone()
        for idx in SAMPLE_LAYERS_17B
        for name, mod in model.model.layers[idx].named_modules()
        if isinstance(mod, torch.nn.Linear)
    }

    configs = [
        ("int8 g=128", 8, "group", 128),
        ("int4 g=128", 4, "group", 128),
        ("int4 整张量", 4, "tensor", 128),
        ("int3 g=128", 3, "group", 128),
    ]
    rows = []
    for label, bits, gran, gs in configs:
        per_layer = []
        for idx in SAMPLE_LAYERS_17B:
            layer = model.model.layers[idx]
            for name, mod in layer.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    w = saved[(idx, name)].to(device=device, dtype=torch.float32)
                    wq = quantize_asym(w, bits=bits, granularity=gran, group_size=gs, axis=-1)
                    mod.weight.data.copy_(wq.to(mod.weight.dtype))

            kw = {}
            for k, v in layer_io[idx]["kw"].items():
                if isinstance(v, tuple):
                    kw[k] = tuple(t.to(device) for t in v)
                elif isinstance(v, torch.Tensor):
                    kw[k] = v.to(device)
                else:
                    kw[k] = v
            num, den = 0.0, 0.0
            for xb, yb in zip(layer_io[idx]["x"], layer_io[idx]["y"]):
                out = layer(xb.to(device), **kw)
                yq = (out[0] if isinstance(out, tuple) else out).float()
                yf = yb.to(device).float()
                num += (yq - yf).pow(2).sum().item()
                den += yf.pow(2).sum().item()
            per_layer.append((num / max(den, 1e-12)) ** 0.5)
        rows.append((label, sum(per_layer) / len(per_layer), per_layer))

    del model, layer_io, saved
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main():
    seed_all(0)
    device = "cuda"
    with Timer() as total_t:
        tok, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=device)
        chunks = poem_chunks(tok, split="test", n_chunks=TEST_CHUNKS, seq_len=SEQ_LEN)
        saved = clone_linear_weights(model)

        configs = [
            ("BF16 基线", 16, None, None),
            ("int8 g=128", 8, "group", 128),
            ("int4 g=64", 4, "group", 64),
            ("int4 g=128", 4, "group", 128),
            ("int4 通道", 4, "channel", "channel"),
            ("int4 整张量", 4, "tensor", None),
            ("int3 g=128", 3, "group", 128),
        ]

        results = []
        for label, bits, gran, gs in configs:
            restore_linear_weights(model, saved)
            if bits < 16:
                apply_rtn(model, bits=bits, granularity=gran, group_size=gs or 128, asymmetric=True)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            stats = eval_ppl(model, chunks, batch_size=4, device=device)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            mem = weight_memory_breakdown(model, bits=bits, group_size=gs, asymmetric=True)
            results.append({
                "label": label,
                "bits": bits,
                "ppl": stats["ppl"],
                "ppl_std": stats["ppl_std"],
                "nll": stats["nll_mean"],
                "nll_std": stats["nll_std"],
                "quant_mb": mem["quant_mb"],
                "meta_mb": mem["meta_mb"],
                "unquant_mb": mem["unquant_mb"],
                "total_mb": mem["total_mb"],
                "eff_bits": mem["eff_bits"],
                "peak_mb": peak_mb,
                "quant_params": mem["quant_params"],
                "unquant_params": mem["unquant_params"],
            })

        del model, saved
        gc.collect()
        torch.cuda.empty_cache()

        rows_17b = eval_17b_sampled_layers(device)

    base = results[0]
    print(
        f"Qwen3-0.6B 参数拆账：线性层 {base['quant_params']/1e6:.1f}M（可量化），"
        f"嵌入与归一化 {base['unquant_params']/1e6:.1f}M（不量化），"
        f"评测集 {TEST_CHUNKS} 段 × {SEQ_LEN} token"
    )
    print(fmt.table(
        ["设置", "有效位", "线性(MB)", "刻度(MB)", "嵌入(MB)", "总权重(MB)", "模拟峰值(MB)", "困惑度", "块标准差"],
        [
            [
                r["label"], f"{r['eff_bits']:.2f}", f"{r['quant_mb']:.1f}", f"{r['meta_mb']:.1f}",
                f"{r['unquant_mb']:.1f}", f"{r['total_mb']:.1f}", f"{r['peak_mb']:.0f}",
                f"{r['ppl']:.2f}", f"±{r['ppl_std']:.2f}",
            ]
            for r in results
        ],
    ))

    print("\nQwen3-1.7B 抽样 4 层（第 0/9/18/27 层）单层输出相对 L2 误差（8×512 测试块）：")
    print(fmt.table(
        ["设置", "4层均值", "L0", "L9", "L18", "L27"],
        [
            [lbl, fmt.pct(mean_e, 2)] + [fmt.pct(e, 2) for e in per_l]
            for lbl, mean_e, per_l in rows_17b
        ],
    ))
    print(f"\n总耗时：{total_t.seconds:.1f}s")

    rec = Rec(__file__)
    # 排除崩溃的整张量组，避免纵轴跨 5 个数量级压扁其余 6 根柱子（完整数值见下方拆账表）
    bar_rows = [r for r in results if r["label"] != "int4 整张量"]
    tensor_row = next(r for r in results if r["label"] == "int4 整张量")
    rec.bar(
        "rtn",
        "Qwen3-0.6B 各 RTN 量化设置的留出唐诗困惑度",
        categories=[r["label"] for r in bar_rows],
        series=[{"name": "困惑度", "values": [r["ppl"] for r in bar_rows]}],
        y={"label": "困惑度（越低越好）", "min": 0},
        note=(
            f"留出测试集 {TEST_CHUNKS} 段 × {SEQ_LEN} token，非对称均匀量化；"
            f"int4 整张量已崩溃（{tensor_row['ppl']/1e6:.2f}×10⁶），见下表"
        ),
    )

    def _fmt_ppl(v):
        return f"{v / 1e6:.2f}×10⁶" if v >= 1e5 else f"{v:.1f}"

    rec.table(
        "memory",
        "Qwen3-0.6B 权重显存拆账与困惑度（非对称 RTN）",
        columns=["设置", "线性层(MB)", "刻度开销(MB)", "未量化(MB)", "理论总重(MB)", "困惑度"],
        rows=[
            [
                r["label"],
                f"{r['quant_mb']:.1f}",
                f"{r['meta_mb']:.1f}",
                f"{r['unquant_mb']:.1f}",
                f"{r['total_mb']:.1f}",
                _fmt_ppl(r["ppl"]),
            ]
            for r in results
        ],
        align=["l", "r", "r", "r", "r", "r"],
        note=f"线性层 {base['quant_params']/1e6:.1f}M 按目标位宽+fp16刻度计，嵌入与归一化保持 bf16",
    )
    rec.save()


if __name__ == "__main__":
    main()
