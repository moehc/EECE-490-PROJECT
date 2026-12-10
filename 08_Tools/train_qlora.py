#!/usr/bin/env python3
"""Runs OPCA's finetune/train_lora.py unchanged, with one fix for --quant 4bit.

train_lora.py prepares the 4-bit model with peft.prepare_model_for_kbit_training(), whose gradient
checkpointing defaults to the re-entrant variant. On Colab's current PyTorch that variant sees no input
that requires a gradient, so the loss has no grad_fn ("element 0 of tensors does not require grad"). The
16-bit path already uses use_reentrant=False; this wrapper makes the 4-bit path do the same.

    python3 train_qlora.py OPCA_DIR [train_lora.py arguments...]
"""
import os
import runpy
import sys

for k, v in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
             "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "WANDB_DISABLED": "true",
             "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}.items():
    os.environ.setdefault(k, v)

import peft  # noqa: E402

_prepare = peft.prepare_model_for_kbit_training


def prepare_non_reentrant(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=None):
    model = _prepare(model, use_gradient_checkpointing=use_gradient_checkpointing,
                     gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()  # harmless with use_reentrant=False; belt and braces
    print("train_qlora: gradient checkpointing with use_reentrant=False", flush=True)
    return model


peft.prepare_model_for_kbit_training = prepare_non_reentrant
opca = sys.argv[1]
script = os.path.join(opca, "finetune", "train_lora.py")
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
