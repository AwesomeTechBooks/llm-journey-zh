# timeout: 600
"""因果掩码：训练两个一层语言模型，一个只能看左边，一个能看整段。

非因果模型在训练时能从下一个位置“抄”到答案，损失会掉到很低；但生成时没有下一个字，
输入分布和训练时不一样。这里把两种模型的损失、掩码和生成都录下来；另外用同样的
train_lm 配方和步数训练一个 n_layer=0 的 bigram（只有嵌入和输出层）作对照。
"""
import torch

from attention import causal_mask, full_mask
from common.fmt import table
from common.gpt import GPTConfig, build
from common.poems import load_poems, lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_eval, seed_all, train_lm

STEPS = 800
D, H, CTX = 192, 3, 128
BATCH = 64

v, dev = vocab(), device()
train_tokens, val_tokens = lm_tokens("train"), lm_tokens("val")
print(f"训练语料 {len(train_tokens) / 1e6:.1f}M 字，验证 {len(val_tokens) / 1e4:.1f} 万字")


def make(causal, n_layer=1, pos="learned"):
    """每次 build 前重置同一个种子：因果和不掩码两组拿到同样的初始参数。"""
    seed_all(0)
    cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=n_layer, n_head=H, d=D, causal=causal, pos=pos)
    return build(cfg).to(dev)


models, hists = {}, {}
for causal in (True, False):
    name = "因果" if causal else "不掩码"
    model = make(causal)
    hist = train_lm(model, train_tokens, val_tokens, steps=STEPS, batch_size=BATCH,
                    lr=1e-3, eval_every=200)
    models[name], hists[name] = model, hist
    print(f"{name}：{fmt_count(count_params(model))} 参数，训练损失 {hist['train'][-1][1]:.3f}，"
          f"验证损失 {hist['val'][-1][1]:.3f}")

# bigram：n_layer=0、pos="none"，每个位置只看自己（也就是上一个字），训练配方和步数同上。
bigram = make(True, n_layer=0, pos="none")
bigram_hist = train_lm(bigram, train_tokens, val_tokens, steps=STEPS, batch_size=BATCH,
                       lr=1e-3, eval_every=200)
bigram_val = lm_eval(bigram, val_tokens, CTX, batch_size=BATCH)
print(f"bigram（0 层，只看前一个字）：{fmt_count(count_params(bigram))} 参数，"
      f"训练损失 {bigram_hist['train'][-1][1]:.3f}，验证损失 {bigram_val:.3f}")

causal_val = lm_eval(models["因果"], val_tokens, CTX, batch_size=BATCH)
rows = [["bigram（只看前一个字）", fmt_count(count_params(bigram)), "前 1 个字", bigram_val],
        ["1 层自注意力（因果）", fmt_count(count_params(models["因果"])), "整个前缀", causal_val]]
print(table(["模型", "参数量", "能看到", "验证损失（nat）"], rows, align=["l", "r", "l", "r"]))

# 同一段测试诗，两个模型各往下写 10 个字
poem = next(p for p in load_poems("test", {"五绝"}) if all(c in v.stoi for c in p["text"]))
prompt = poem["lines"][0]
ids = torch.tensor([v.encode(prompt)], device=dev)
out, steps = models["因果"].generate(ids, steps=10, greedy=True, record=6)
causal_text = v.decode(out)
print(f"因果：{prompt} → {causal_text}（原诗下一句：{poem['lines'][1]}）")


@torch.no_grad()
def generate_uncausal(model, ids, steps, k=6):
    """非因果模型不能走 generate()：它没有因果掩码，这里每步重看整段前缀。"""
    model.eval()
    cur = torch.tensor([ids], device=dev)
    outs, recs = [], []
    for _ in range(steps):
        logits, _, _ = model(cur[:, -CTX:])
        p = logits[0, -1].float().softmax(-1)
        top = p.topk(k)
        nxt = int(p.argmax())
        recs.append({"cands": [[v.itos[int(i)], float(q)] for q, i in zip(top.values, top.indices)],
                     "chosen": v.itos[nxt]})
        outs.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], device=dev)], dim=1)
    return outs, recs


bad_ids, bad_steps = generate_uncausal(models["不掩码"], v.encode(prompt), 10)
bad_text = v.decode(bad_ids)
print(f"不掩码：{prompt} → {bad_text}")

# 掩码矩阵：8 个字，1 表示这个位置能看那个位置
mask_text = "床前明月光疑是地"
n = len(mask_text)
rec = Rec(__file__)
rec.heat("mask", "每个位置能看哪些位置（1 = 可见）",
         [{"name": "因果掩码", "rows": list(mask_text), "cols": list(mask_text), "values": causal_mask(n)},
          {"name": "不掩码", "rows": list(mask_text), "cols": list(mask_text), "values": full_mask(n)}],
         row_label="正在算的位置", col_label="被看的位置", range=[0, 1],
         note="上三角置 -∞ 就是因果掩码；不掩码时每个位置能看整段")
rec.curve("loss", "训练损失和验证损失",
          [{"name": f"{name} 训练", "x": [s for s, _ in hists[name]["train"]],
            "y": [l for _, l in hists[name]["train"]]} for name in ("因果", "不掩码")] +
          [{"name": f"{name} 验证", "x": [s for s, _ in hists[name]["val"]],
            "y": [l for _, l in hists[name]["val"]]} for name in ("因果", "不掩码")],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）", "min": 0})
rec.table("summary", "只看前一个字，还是看整个前缀",
          ["模型", "参数量", "能看到", "验证损失（nat）"], rows, align=["l", "r", "l", "r"],
          note="验证集同一批 20 × 64 个窗口；两个模型用同一 train_lm 配方和 800 步")
rec.gen("gen_bad", "非因果模型逐字生成", prompt=list(prompt) + ["→"], steps=bad_steps,
        note="训练时能看见下一个位置，生成时没有下一个字")
rec.gen("gen", "因果模型逐字生成", prompt=list(prompt) + ["→"],
        steps=[{"cands": [[v.itos[int(i)], float(p)] for i, p in zip(s["ids"], s["probs"])],
                "chosen": v.itos[s["chosen"]]} for s in steps],
        note="贪心解码，每步显示概率最高的 6 个字")
rec.save()
