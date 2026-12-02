"""远程单卡 RTX 3090 训练 Qwen3.5-9B QLoRA 的稀疏 lm_head 启动脚本。

原理说明：
- 本项目命令微调开启了 `train_on_prompt: false`，每条约 1,800~2,200 token 的样本里，
  前面绝大部分提示词和历史的 label 都是 `-100`（不参与损失计算），只有末尾约 20~80 个
  assistant 命令 token 真正计算交叉熵。
- Qwen3.5 词表高达 248,320，框架默认对整条序列算 `lm_head` + `fp32` 交叉熵会吃掉 ~5.5 GB 显存。
- 本脚本在不改动 `.venv` 源码的前提下，利用 `Qwen3_5ForConditionalGeneration.forward` 原生的
  `logits_to_keep` 参数，仅对从第一个有效标签前一位开始的尾部隐藏状态执行 `lm_head` 投影并切齐
  `labels`，与全量计算在数学上 100% 逐位等价，可省去 ~5 GB 显存并加快单步速度。

服务器运行示例（单卡 GPU 3 纯离线）：
    CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    python finetune/scripts/2026-11-29/run_qwen35_9b_1x3090.py
"""
from __future__ import annotations

import sys

from llamafactory.train.tuner import run_exp
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

_orig_forward = Qwen3_5ForConditionalGeneration.forward
_logged = False


def _sparse_lmhead_forward(self, *args, **kwargs):
    global _logged
    labels = kwargs.get("labels", None)
    if labels is not None and kwargs.get("logits_to_keep", 0) == 0:
        valid = labels.ne(-100).nonzero(as_tuple=False)
        start = max(0, int(valid[:, 1].min().item()) - 1) if valid.numel() > 0 else max(0, labels.shape[1] - 2)
        if start > 0:
            k = int(labels.shape[1] - start)
            kwargs["labels"] = labels[:, start:]
            kwargs["logits_to_keep"] = k
            if not _logged:
                print(f"[sparse_lmhead] active: seq_len={labels.shape[1]} -> lm_head_tokens={k}", flush=True)
                _logged = True
    return _orig_forward(self, *args, **kwargs)


def main() -> None:
    Qwen3_5ForConditionalGeneration.forward = _sparse_lmhead_forward
    config_path = sys.argv[1] if len(sys.argv) > 1 else "finetune/configs/command_qlora_qwen35_9b_1x3090.yml"
    sys.argv = ["train", config_path]
    run_exp()


if __name__ == "__main__":
    main()
