# timeout: 300
# needs: ch12/12_1_train
"""载入第 12 章训练的诗 GPT base，给三个上句各续 24 步，并录下逐步候选。"""
import time

import torch

from common.fmt import table
from common.gpt import load
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all

STEPS = 24
PROMPTS = ["床前明月光，", "白日依山尽，", "木末芙蓉花，"]
PRINT = lambda s: s.replace("\n", "⏎")

seed_all(0)
v, dev = vocab(), device()

t0 = time.perf_counter()
model, meta = load(ckpt("poem_gpt/base.pt"), device=dev)
load_s = time.perf_counter() - t0
model.eval()
print(f"诗 GPT base：{fmt_count(count_params(model))} 参数，{model.cfg.n_layer} 层，d={model.cfg.d}，"
      f"ctx={model.cfg.ctx}；第 {meta['step']} 步，验证损失 {meta['val']:.3f}")
torch.cuda.reset_peak_memory_stats()


@torch.no_grad()
def write(prompt, n=STEPS, greedy=True, temperature=1.0, top_p=None, seed=0, record=0):
    """续写 n 个 token；返回（文字、每步记录、生成的 token 数、秒数）。
    <eos> 也照常写出来，记成一个换行符：这样温度实验能看满 24 步，而不是在第一个句号后停。"""
    ids = torch.tensor([[v.stoi.get(c, v.unk) for c in prompt]], device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    t0 = time.perf_counter()
    out, steps = model.generate(ids, n, greedy=greedy, temperature=temperature, top_p=top_p,
                                record=record, stop=None, generator=g)
    torch.cuda.synchronize()
    text = "".join("⏎" if int(i) == v.eos else v.itos[int(i)] for i in out)
    return text, steps, len(out), time.perf_counter() - t0


print("\n三个上句各续 24 步（贪心；诗尾的 <eos> 记成 ⏎）")
rows = []
total_s, total_n, first_steps = 0.0, 0, None
for i, prompt in enumerate(PROMPTS):
    text, steps, n, sec = write(prompt, record=50 if i == 0 else 0)
    rows.append([prompt, PRINT(text), n])
    total_s += sec
    total_n += n
    if i == 0:
        first_steps = steps
print(table(["上句", "续写（24 步）", "步数"], rows, align=["l", "l", "r"]))

# 同一个上句，按不同温度各采一次。页面上拖滑块只重算候选的概率，不会改写已经选定的字；
# 这里真的重新采样，用来看文字会变成什么样。
print("\n同一个上句，换温度各采 24 字（top-p 0.9，种子 0）")
for T in (0.05, 1.0, 1.8):
    text, _, n, _ = write(PROMPTS[0], greedy=False, temperature=T, top_p=0.9, seed=0)
    print(f"  T={T:<4} {PRINT(text)}")

peak = torch.cuda.max_memory_allocated() / 2**30
speed = total_n / total_s
cost = [
    ["模型加载", f"{load_s:.2f} 秒"],
    ["生成 3×24 步", f"{total_s:.2f} 秒"],
    ["生成速度", f"{speed:.1f} token/s"],
    ["峰值显存", f"{peak:.2f} GiB"],
]
print("\n" + table(["项目", "数值"], cost))

# 逐步候选：每步只存前 50 个 logit，页面上的温度和 top-p 滑块在浏览器里重算概率。
gen_steps = []
for st in first_steps:
    gen_steps.append({
        "logits": [["⏎" if i == v.eos else PRINT(v.itos[i]), l] for i, l in zip(st["ids"], st["logits"])],
        "chosen": "⏎" if st["chosen"] == v.eos else PRINT(v.itos[st["chosen"]]),
    })

rec = Rec(__file__)
rec.gen("poem", "实测 0-2 给上句逐字续写", prompt=list(PROMPTS[0]), steps=gen_steps, sampling=True,
        note="贪心续写；诗尾的 <eos> 记成 ⏎ 继续写满 24 步；每步只存前 50 个 logit，页面按这 50 个归一化")
rec.table("cost", "实测 0-3 诗 GPT 的生成开销", ["项目", "数值"], cost, align=["l", "r"],
          note="本机一次运行；三个上句各 24 步，含标点和诗尾的 ⏎；峰值显存含模型和生成过程")
rec.save()
