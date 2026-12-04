# timeout: 300
# needs: ch04/4_1_long_distance
"""弄坏它：把 LSTM 的遗忘门固定为 0，细胞状态每一步都被清掉。"""
from common.fmt import table
from common.paths import ckpt
from common.rec import Rec
from common.train import count_params, fmt_count
from recall import LENGTHS, RecallTask, accuracy, load_model, save_model, train_recall

test = RecallTask("test", seed=123)
normal, _ = load_model(ckpt("ch04/recall_lstm.pt"))
acc_normal = accuracy(normal, test)

model, hist = train_recall("lstm_forget0", steps=2000, seed=0)
acc_zero = accuracy(model, test)
save_model(ckpt("ch04/recall_lstm_forget0.pt"), model, "lstm_forget0")
print(f"正常 LSTM：{fmt_count(count_params(normal))} 参数")
print(f"遗忘门固定 0：{fmt_count(count_params(model))} 参数，最后一段训练损失 "
      f"{hist['train'][-1][1]:.2f}")

print()
rows = [[f"{L} 字", f"{acc_normal[L]:.1%}", f"{acc_zero[L]:.1%}"] for L in LENGTHS]
print(table(["长度", "正常 LSTM", "遗忘门固定 0"], rows))

rec = Rec(__file__)
rec.bar("forget_zero", "把遗忘门固定为 0 之后的延迟回忆准确率",
        [f"{L} 字" for L in LENGTHS],
        [{"name": "正常 LSTM", "values": [acc_normal[L] for L in LENGTHS]},
         {"name": "遗忘门固定 0", "values": [acc_zero[L] for L in LENGTHS]}],
        y={"label": "准确率", "percent": True, "min": 0, "max": 1},
        note="每个长度 200 段测试序列；两个模型都训练 2,000 步")
rec.save()
