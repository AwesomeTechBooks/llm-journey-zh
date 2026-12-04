"""示例用到的目录，都可以用环境变量改。"""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # src/code
DATA = Path(os.environ.get("LLMBOOK_DATA", CODE.parents[1] / "data"))      # 语料（prepare_data.py 的输出）
CKPT = Path(os.environ.get("LLMBOOK_CKPT", CODE.parents[1] / "ckpt"))      # 示例之间共享的模型参数
MODELS = Path(os.environ.get("LLMBOOK_MODELS", Path.home() / "llmbook-models"))  # 下载好的开源模型


def model_path(name):
    """开源模型的位置：先找 $LLMBOOK_MODELS/<名字>，找不到就用 Hugging Face 上的仓库名。"""
    hub = {"Qwen3-0.6B": "Qwen/Qwen3-0.6B", "Qwen3-0.6B-Base": "Qwen/Qwen3-0.6B-Base",
           "Qwen3-1.7B": "Qwen/Qwen3-1.7B", "Qwen3-1.7B-Base": "Qwen/Qwen3-1.7B-Base",
           "Qwen3.5-0.8B": "Qwen/Qwen3.5-0.8B", "gpt2": "openai-community/gpt2",
           "bert-base-chinese": "google-bert/bert-base-chinese",
           "granite-3.1-1b-a400m-instruct": "ibm-granite/granite-3.1-1b-a400m-instruct"}
    local = MODELS / name
    return str(local) if local.is_dir() else hub.get(name, name)


def ckpt(name):
    """示例保存或读取的参数文件，例如 ckpt('ch06/additive.pt')。"""
    p = CKPT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
