# 大模型之路：从过去到未来

从 RNN、LSTM 讲到注意力、Transformer、BERT、GPT，再到现代大模型的结构（RMSNorm、SwiGLU、RoPE、GQA、MLA）、MoE、
预训练、后训练（SFT、LoRA、DPO、GRPO）、推理性能、量化、评测和可解释性。全书只用一份语料——全唐诗：同一个写诗任务，
交给一代又一代的模型去学，看上一代的毛病是什么、这一代怎么解决、又留下了什么；真实模型的行为用 Qwen3、Qwen3.5、
Granite 3.1 MoE、GPT-2、bert-base-chinese 这些开源模型来看。10 部分 35 章，另有前言和 5 个附录。

在线阅读：<https://awesometechbooks.github.io/llm-journey-zh/>

- `src/`：各章 Markdown，`src/SUMMARY.md` 是目录；`src/code/chNN/` 是各章的示例（文件名“小节号_名字.py”），
  `src/code/common/` 是公共代码（诗 GPT、训练循环、语料、录制器）；`src/figs/` 是示意图。
- 168 个示例都在一块 8 GB 的笔记本显卡（RTX 5060）上实际运行过一次。`.out` 是那一次运行的输出，
  `.rec.json` 是运行时录下的模型内部数据（注意力、候选概率、损失曲线、显存……），页面上的“实测图”由它画出；
  两者都由检查脚本生成，不是手写的。
- 环境：Python 3.12，PyTorch 2.14（CUDA 13.0），transformers 5.25，peft 0.22，bitsandbytes 0.50。运行方法见前言 0.4 节。
  自己训练的小模型在 CPU 上也能跑，只是慢；真实模型的实验需要一块支持 bf16 的 NVIDIA GPU。
- 数据和模型不随仓库发布：
  - 语料用 `src/code/common/prepare_data.py` 从 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)（MIT）生成，文件开头写了下载办法；
  - 开源模型从 Hugging Face 下载，本书用到的都是 Apache-2.0 或 MIT 许可；
  - 第 32 章的评测题自己下载：GSM8K（`openai/gsm8k`，MIT）、MMLU（`cais/mmlu`，MIT）、
    [GAOKAO-Bench](https://github.com/OpenLMLab/GAOKAO-Bench)（Apache-2.0），书里只给汇总分数。
- 论文按 arXiv 编号引用（附录 D 有年表），正文用自己的话写，图都是自己画的，不复制论文插图。
- 图：`theme/fig.js` 把 JSON 写的示意图画成 SVG，`theme/viz.js` 读 `.rec.json` 画实测图（可以悬停看数值、切换层和头、
  回放逐字生成），`theme/*_preprocess.py` 是对应的 mdBook 预处理器，构建时需要 `python3`。
- 网页由 GitHub Actions 调用 [platform](https://github.com/AwesomeTechBooks/platform) 的流水线用 mdBook 构建，仓库里不含生成的 HTML。

## 许可证

- 文字和图：CC BY 4.0（[LICENSE](LICENSE)）
- 示例代码：MIT（[LICENSE-CODE](LICENSE-CODE)）
