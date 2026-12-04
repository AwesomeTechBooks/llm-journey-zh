# needs: ch03/3_1_rnn_poem
# needs: ch02/2_1_mlp_lm
# timeout: 240
"""和第 2 章的固定窗口 MLP 比：在同一批目标字位上，各用各的历史算按字交叉熵。"""
import torch
import torch.nn.functional as F

from ch02.mlp import WindowMLP, generate as mlp_generate
from common.fmt import table
from common.paths import ckpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count
from rnn import generate as rnn_generate, load

PROMPT = "床前明月光，"
NEW = 32
N_BATCH, BATCH = 64, 64


@torch.no_grad()
def aligned_losses(rnn, mlp, tokens, dev, n_batches=N_BATCH, batch=BATCH, seed=1234):
    """同一批目标字位：RNN 用前 128 个字，MLP 用前 8 个字，目标都是 tokens[p]。

    返回（RNN 平均损失, MLP 平均损失）。固定种子，两个模型看到的目标位置完全一样。
    """
    g = torch.Generator().manual_seed(seed)
    rnn.eval()
    mlp.eval()
    r_tot = m_tot = 0.0
    n = 0
    for _ in range(n_batches):
        p = torch.randint(128, len(tokens) - 1, (batch,), generator=g)
        idx = p.tolist()
        y = tokens[p].to(dev)
        xr = torch.stack([tokens[j - 128:j] for j in idx]).to(dev)      # [B, 128]
        logits, _, _ = rnn(xr, None)
        r_tot += F.cross_entropy(logits[:, -1], y, reduction="sum").item()
        xm = torch.stack([tokens[j - 8:j] for j in idx]).to(dev)        # [B, 8]
        logits_m, _, _ = mlp(xm, y)
        m_tot += F.cross_entropy(logits_m, y, reduction="sum").item()
        n += batch
    rnn.train()
    mlp.train()
    return r_tot / n, m_tot / n


v, dev = vocab(), device()
val_tokens = lm_tokens("val")

rnn, old = load(ckpt("ch03/rnn.pt"), dev)
mlp_ck = torch.load(ckpt("ch02/mlp.pt"), map_location="cpu", weights_only=False)
mlp = WindowMLP(mlp_ck["vocab"], mlp_ck["window"], mlp_ck["dim"], mlp_ck["hidden"])
mlp.load_state_dict(mlp_ck["state"])
mlp.to(dev)

rnn_val, mlp_val = aligned_losses(rnn, mlp, val_tokens, dev)
rnn_text, _, _ = rnn_generate(rnn, v, dev, prompt=PROMPT, max_new=NEW, temperature=0.8, seed=0)
mlp_text = v.decode(mlp_generate(mlp, v.encode(PROMPT), NEW, v, dev, seed=0))

print(f"同一批 {N_BATCH * BATCH} 个目标字位（种子 1234），两个模型各用各的历史：")
print(f"RNN：看 {rnn.cfg.ctx} 个字，参数 {fmt_count(count_params(rnn))}，损失 {rnn_val:.4f}")
print(f"MLP：看 {mlp.cfg.ctx} 个字，参数 {fmt_count(count_params(mlp))}，损失 {mlp_val:.4f}")
print(f"损失差 {mlp_val - rnn_val:+.4f} nat/字；参数差 {fmt_count(count_params(mlp) - count_params(rnn))}；"
      f"历史长度 {rnn.cfg.ctx} vs {mlp.cfg.ctx}（{rnn.cfg.ctx // mlp.cfg.ctx} 倍）")
print(f"同一个前缀“{PROMPT}”接着写 {NEW} 个字（采样，温度 0.8）")
print(f"  RNN：{rnn_text}")
print(f"  MLP：{mlp_text}")

rows = [[f"RNN（{rnn.cfg.ctx} 字）", fmt_count(count_params(rnn)), round(rnn_val, 4), rnn_text],
        [f"窗口 MLP（{mlp.cfg.ctx} 字）", fmt_count(count_params(mlp)), round(mlp_val, 4), mlp_text]]
print(table(["模型（看的字数）", "参数", "验证损失（nat/字）"], [r[:3] for r in rows]))

rec = Rec(__file__)
rec.table("summary", "RNN 和固定窗口 MLP 的比较",
          ["模型（看的字数）", "参数", "验证损失（nat/字）", "从同一前缀续写（采样，温度 0.8）"], rows,
          align=["l", "r", "r", "l"],
          note=f"同一批 {N_BATCH * BATCH} 个目标字位（种子 1234）；RNN 用 128 个字的历史、MLP 用 8 个")
rec.save()
