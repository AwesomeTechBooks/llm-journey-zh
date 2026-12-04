# needs: ch26/26_1_preferences
# needs: ch24/24_4_poem_sft
# timeout: 900
"""DPO：从 SFT 诗 GPT 出发，用规则偏好对训练，每 50 步测规则指标、隐式奖励差和 KL。"""
import torch

from common.fmt import pct, table
from common.gpt import load, save
from common.paths import ckpt
from common.poems import tone_table, vocab
from common.rec import Rec
from common.train import device, seed_all
from pref import pair_metrics, rule_metrics, sample_poems, train_dpo

STEPS, EVAL_EVERY = 400, 50
BATCH, LR, WARMUP, BETA = 8, 1e-5, 20, 0.1
BROKEN_STEPS = 400


def run(with_ref=True, steps=STEPS):
    """从 SFT 权重重新出发训练一份策略；ref_sft 只用来测 KL 和隐式奖励，不参与损失。"""
    seed_all(0)
    policy, _ = load(ckpt("poem_gpt/sft.pt"), device=dev)
    ref, _ = load(ckpt("poem_gpt/sft.pt"), device=dev) if with_ref else (None, None)
    if ref is not None:
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)

    def evaluate(step, model):
        m, _ = rule_metrics(model, v, val_titles, tones, greedy=True)
        pm = pair_metrics(model, ref_sft, val_pairs, v, BETA, dev)
        return {"step": step, "rule": m, "pair": pm}

    hist = train_dpo(policy, ref, train_pairs, v, BETA, steps, batch_size=BATCH, lr=LR,
                     warmup=WARMUP, seed=7, eval_every=EVAL_EVERY, eval_fn=evaluate,
                     with_ref=with_ref, device=dev)
    return policy, hist


seed_all(0)
v, dev, tones = vocab(), device(), tone_table()
data = torch.load(ckpt("ch26/preferences.pt"), map_location="cpu", weights_only=False)
train_pairs, val_pairs = data["train"], data["val"]
val_titles = [p["title"] for p in val_pairs]
ref_sft, _ = load(ckpt("poem_gpt/sft.pt"), device=dev)
ref_sft.eval()
print(f"偏好对：{len(train_pairs)} 对训练，{len(val_pairs)} 对留出；β={BETA}，批 {BATCH}，lr={LR:g}")

policy, hist = run()
ev = hist["evals"]
print(f"\nDPO 训练：{STEPS} 步，{hist['seconds']:.1f} 秒；最后 100 步平均损失 "
      f"{sum(hist['loss'][-100:]) / 100:.4f}")
print(table(["步数", "隐式奖励差", "KL", "平仄对位率", "重复率", "格式合规率"],
            [[e["step"], f"{e['pair']['reward_gap']:.4f}", f"{e['pair']['kl']:.4f}",
              pct(e["rule"]["tone"]), pct(e["rule"]["rep"]), pct(e["rule"]["fmt"])] for e in ev],
            align=["r", "r", "r", "r", "r", "r"]))
print(f"SFT 起点：平仄对位率 {pct(ev[0]['rule']['tone'])}，重复率 {pct(ev[0]['rule']['rep'])}，"
      f"格式合规率 {pct(ev[0]['rule']['fmt'])}，规则分 {ev[0]['rule']['score']:.3f}，"
      f"隐式奖励差 {ev[0]['pair']['reward_gap']:.4f}，KL {ev[0]['pair']['kl']:.4f}")

broken, bhist = run(with_ref=False, steps=BROKEN_STEPS)
bev = bhist["evals"][-1]
print(f"\n弄坏它（去掉参考模型，β={BETA}，同样 {BROKEN_STEPS} 步）："
      f"隐式奖励差 {bev['pair']['reward_gap']:.4f}，KL {bev['pair']['kl']:.4f}，"
      f"平仄对位率 {pct(bev['rule']['tone'])}，重复率 {pct(bev['rule']['rep'])}，"
      f"格式合规率 {pct(bev['rule']['fmt'])}")

last = ev[-1]
print()
print(table(["模型", "平仄对位率", "重复率", "格式合规率", "规则分", "隐式奖励差", "KL"],
            [["SFT 起点", pct(ev[0]["rule"]["tone"]), pct(ev[0]["rule"]["rep"]),
              pct(ev[0]["rule"]["fmt"]), f"{ev[0]['rule']['score']:.3f}",
              f"{ev[0]['pair']['reward_gap']:.4f}", f"{ev[0]['pair']['kl']:.4f}"],
             [f"DPO β={BETA}", pct(last["rule"]["tone"]), pct(last["rule"]["rep"]),
              pct(last["rule"]["fmt"]), f"{last['rule']['score']:.3f}",
              f"{last['pair']['reward_gap']:.4f}", f"{last['pair']['kl']:.4f}"],
             ["DPO 去掉参考", pct(bev["rule"]["tone"]), pct(bev["rule"]["rep"]),
              pct(bev["rule"]["fmt"]), f"{bev['rule']['score']:.3f}",
              f"{bev['pair']['reward_gap']:.4f}", f"{bev['pair']['kl']:.4f}"]],
            align=["l", "r", "r", "r", "r", "r", "r"]))

pick = val_pairs[0]["title"]
sft_text = sample_poems(ref_sft, v, [pick], k=1, greedy=True)[0][0]
dpo_text = sample_poems(policy, v, [pick], k=1, greedy=True)[0][0]
brk_text = sample_poems(broken, v, [pick], k=1, greedy=True)[0][0]
print(f"\n留出集第一个题目“{pick}”：")
print(f"  SFT     ：{sft_text[:36]}")
print(f"  DPO     ：{dpo_text[:36]}")
print(f"  无参考  ：{brk_text[:36]}")

save(policy, ckpt("poem_gpt/dpo.pt"), beta=BETA, steps=STEPS, lr=LR,
     train_pairs=len(train_pairs), val_pairs=len(val_pairs), seconds=hist["seconds"])

rec = Rec(__file__)
rec.curve("dpo_reward", "DPO 训练中的隐式奖励差",
          [{"name": "隐式奖励差", "x": hist["step"],
            "y": [e["pair"]["reward_gap"] for e in ev]}],
          x={"label": "训练步数"}, y={"label": "nat/首"},
          note="200 对留出偏好对上测；chosen 的隐式奖励减 rejected，每条回答的 token 求和")
rec.curve("dpo_curve", "DPO 训练中策略对参考模型的 KL",
          [{"name": "KL(π‖π_ref)", "x": hist["step"], "y": [e["pair"]["kl"] for e in ev]}],
          x={"label": "训练步数"}, y={"label": "nat/首"},
          note="200 对留出偏好对上测；每条回答所有答案 token 的 KL 之和再对回答取平均")
rec.bar("before_after", "训练前后的规则指标与去掉参考模型的对照",
        ["平仄对位率", "重复率", "格式合规率"],
        [{"name": "SFT 起点", "values": [ev[0]["rule"]["tone"], ev[0]["rule"]["rep"], ev[0]["rule"]["fmt"]]},
         {"name": f"DPO β={BETA}", "values": [last["rule"]["tone"], last["rule"]["rep"], last["rule"]["fmt"]]},
         {"name": "DPO 去掉参考", "values": [bev["rule"]["tone"], bev["rule"]["rep"], bev["rule"]["fmt"]]}],
        y={"label": "比例", "percent": True, "min": 0, "max": 1},
        note="200 个留出题目上贪心生成各 1 首；平仄和格式越高越好，重复率越低越好")

# 逐字生成回放：取留出集第一个题目，不挑选样本
prompt = f"题：{pick}；诗："
ids = torch.tensor([v.encode(prompt)], device=dev)
out, steps = policy.generate(ids, 48, greedy=True, record=6, stop=v.eos)
gen_steps = [{"cands": [[v.itos[i], pr] for i, pr in zip(st["ids"], st["probs"])],
              "chosen": v.itos[st["chosen"]]} for st in steps]
rec.gen("sample", f"DPO 后按题目“{pick}”逐字写诗", prompt=list(prompt), steps=gen_steps,
        note="200 对留出里的第一个题目，贪心解码；每步显示概率最高的 6 个候选字")
rec.save()
