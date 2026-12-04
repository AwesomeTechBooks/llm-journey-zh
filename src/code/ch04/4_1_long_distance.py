# timeout: 300
"""延迟回忆：开头放一个字，隔 L−1 个字再问它是谁。

RNN、LSTM、GRU 各训练 2,000 步，在 8 档长度上测同一个测试集。
"""
from common.fmt import table
from common.poems import vocab
from common.paths import ckpt
from common.rec import Rec
from common.train import Timer, count_params, fmt_count
from recall import LENGTHS, RecallTask, accuracy, save_model, train_recall

STEPS = 2000
MODELS = [("rnn", "RNN", "recall_rnn.pt"),
          ("lstm", "LSTM", "recall_lstm.pt"),
          ("gru", "GRU", "recall_gru.pt")]

print(f"字表 {len(vocab())} 个字；目标字取最常见的 128 个")
test = RecallTask("test", seed=123)
accs, params, losses = {}, {}, {}
with Timer() as t_all:
    for kind, name, ckpt_name in MODELS:
        with Timer() as t:
            model, hist = train_recall(kind, steps=STEPS, seed=0)
        acc = accuracy(model, test)
        save_model(ckpt(f"ch04/{ckpt_name}"), model, kind)
        accs[name] = acc
        params[name] = count_params(model)
        losses[name] = hist["train"][-1][1]
        print(f"{name}：嵌入 64、隐层 64，参数 {fmt_count(params[name])}，"
              f"训练 {STEPS} 步用了 {t.seconds:.0f} 秒，最后一段训练损失 {losses[name]:.2f}")

print()
rows = [[f"{L} 字"] + [f"{accs[n][L]:.1%}" for _, n, _ in MODELS] for L in LENGTHS]
print(table(["长度"] + [n for _, n, _ in MODELS], rows))
print()
best = {n: max(LENGTHS, key=lambda L: accs[n][L]) for _, n, _ in MODELS}
rows = [[n, fmt_count(params[n]), f"{best[n]} 字", f"{accs[n][best[n]]:.1%}",
         f"{accs[n][80]:.1%}"] for _, n, _ in MODELS]
print(table(["模型", "参数量", "最好长度", "最好准确率", "80 字准确率"], rows))
print(f"三个模型合计 {t_all.seconds:.0f} 秒")

rec = Rec(__file__)
rec.bar("acc_by_len", "延迟回忆的准确率：隔多远还记得", [f"{L} 字" for L in LENGTHS],
        [{"name": n, "values": [accs[n][L] for L in LENGTHS]} for _, n, _ in MODELS],
        y={"label": "准确率", "percent": True, "min": 0, "max": 1},
        note="每个长度 200 段测试序列；目标字从最常见的 128 个字里抽")
rec.table("summary", "延迟回忆：参数量和在 80 字上的准确率",
          ["模型", "参数量", "80 字准确率"],
          [[n, fmt_count(params[n]), f"{accs[n][80]:.1%}"] for _, n, _ in MODELS])
rec.save()
