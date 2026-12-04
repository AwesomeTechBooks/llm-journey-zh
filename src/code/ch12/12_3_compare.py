# needs: ch12/12_1_train
# needs: ch03/3_1_rnn_poem
# needs: ch04/4_4_lstm_gates
"""同一份验证集上，第 3 章的 RNN、第 4 章的 LSTM 和本章的诗 GPT 对照。

RNN/LSTM 不重跑：损失、参数、训练秒数取自它们各自的 ckpt/chNN/summary.json；
验证窗口和本章的 lm_eval 完全相同（固定种子 1234，20 批 64×128）。
"""
import json

from common.fmt import table
from common.gpt import load
from common.paths import CKPT, ckpt
from common.poems import lm_tokens
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_eval


def read_summary(ch):
    path = CKPT / ch / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


dev = device()
val_tokens = lm_tokens("val")
gpt, data = load(ckpt("poem_gpt/base.pt"), device=dev)
gpt_val = lm_eval(gpt, val_tokens, gpt.cfg.ctx, batch_size=64, batches_n=20, seed=1234, device=dev)
gpt_seconds = data.get("seconds")

rows, samples = [], []
for ch, label in (("ch03", "RNN"), ("ch04", "LSTM")):
    s = read_summary(ch)
    if s is None:
        rows.append([f"{label}（第 {ch[-2:].lstrip('0')} 章未提供）", "—", "—", "—"])
        print(f"{label}：第 {ch[-2:].lstrip('0')} 章的小结还没写，这一行空着")
        continue
    if s.get("ctx") != gpt.cfg.ctx:
        print(f"{label} 的 ctx={s.get('ctx')}，和 GPT 的 {gpt.cfg.ctx} 不同，不能直接比")
    rows.append([label, fmt_count(s["params"]), f"{s['val_loss']:.3f}", f"{s['seconds']:.0f}"])
    samples.append((label, s.get("sample", "")))

rows.append(["GPT", fmt_count(count_params(gpt)), f"{gpt_val:.3f}", f"{gpt_seconds:.0f}"])
print(f"同一份验证集：{len(val_tokens)} 个 token 里固定抽 20 批 64×128 的窗口")
print(table(["模型", "参数", "验证损失", "训练秒数"], rows))
if samples:
    print("\n第 3、4 章录下的样本：")
    for label, text in samples:
        print(f"  {label}：{text}")
print(f"\nGPT：12_1 录下的最好验证损失是 {data.get('val'):.3f}，"
      f"这里用同一批窗口复算得到 {gpt_val:.3f}")

rec = Rec(__file__)
rec.table("table", "RNN、LSTM 和诗 GPT 在同一份验证集上",
          ["模型", "参数", "验证损失", "训练秒数"], rows,
          align=["l", "r", "r", "r"],
          note="RNN/LSTM 的数字来自第 3、4 章录下的小结；验证窗口和 GPT 相同；损失单位 nat/字；训练步数不同，秒数只作参考")
rec.save()
