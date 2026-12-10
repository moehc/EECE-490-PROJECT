#!/usr/bin/env python3
"""LoRA / QLoRA fine-tuning of the inline-completion model on FIM data from prepare_data.py.

    python3 finetune/train_lora.py --base models/.src/qwen2.5-coder-1.5b --data data/ft --out runs/fim-lora

Prompts are built with opca_ft.layout, the Python port of opca-inferd's FIM prompt builder
(checked against the same golden cases as the C++), so the adapter is trained on exactly the
prompts it will be served. Loss is on the middle and the end-of-text token only.

--quant 4bit   QLoRA: the base in 4-bit NF4 (bitsandbytes), adapters in 16-bit. Fits a 6 GB GPU.
--quant none   LoRA on a 16-bit base (bf16 where supported, else fp16). Faster on a 12+ GB GPU.
On a machine without a GPU it runs in fp32 on the CPU (for the smoke test with a tiny model).

Runs offline: the base is a local directory, the Hugging Face libraries are put in offline mode and
no experiment tracker is enabled. Output: <out>/adapter (PEFT safetensors) and <out>/train_report.json.
"""

import os

# Before any Hugging Face import: no network, no telemetry.
for k, v in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
             "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "WANDB_DISABLED": "true",
             "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}.items():
    os.environ.setdefault(k, v)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opca_ft.layout import Budget, Chunk, FimInput, build_fim_prompt, hf_tokenize_fn, special_from_tokenizer  # noqa: E402

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def encode(sample, tok, special, eos_id, budget, args, rng):
    """Token ids and labels for one sample, or None if it cannot fit."""
    middle = tok(sample["middle"])
    if not middle or len(middle) > args.max_middle_tokens:
        return None
    # The IDE does not always send a file name (llama.vscode never does): the header then says "file".
    filename = f"{sample['repo']}/{sample['path']}" if rng.random() < args.filename_prob else ""
    inp = FimInput(prefix=sample["prefix"], suffix=sample["suffix"], filename=filename, repo=args.repo_name,
                   extra=[Chunk(c["filename"], c["text"]) for c in sample.get("extra", [])])
    b = Budget(budget.max_prefix, budget.max_suffix, budget.max_extra, args.max_len - len(middle) - 1)
    p = build_fim_prompt(inp, special, b, tok)
    ids = p.tokens + middle + [eos_id]
    labels = [-100] * len(p.tokens) + middle + [eos_id]
    if len(ids) > args.max_len:
        return None
    return {"input_ids": ids, "labels": labels}


def left_pad_collate(batch, pad_id):
    """Left padding: every sequence ends with its labelled tokens (middle + end of text), so the
    labelled positions of the whole batch are the last columns (see tail_loss_sum). Rotary position
    embeddings depend only on relative positions, so the offset does not change the model's view."""
    import torch
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, n - L:] = torch.tensor(b["input_ids"])
        labels[i, n - L:] = torch.tensor(b["labels"])
        mask[i, n - L:] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def tail_loss_sum(model, inputs):
    """Summed next-token cross entropy over the labelled tokens, and their number.

    The usual causal-LM loss materializes batch x length x vocabulary logits in fp32: 5 GB at 4 x 2048 x
    151,936, which ran a 16 GB T4 out of memory, although only the middle (at most --max-middle-tokens)
    carries labels. With left padding the labelled tokens are the last columns, so the model is asked
    for logits of the last (middle + 1) positions only (logits_to_keep). Same loss, a fraction of the
    memory and of the output-layer compute."""
    import torch
    labels = inputs["labels"]
    L = labels.shape[1]
    labelled = labels.ne(-100)
    if not bool(labelled.any()):
        raise ValueError("a batch without labelled tokens")
    first = int(torch.where(labelled.any(1), labelled.float().argmax(1), torch.full_like(labels[:, 0], L)).min())
    keep = min(L, L - first + 1)  # logits at positions L-keep .. L-1 predict tokens L-keep+1 .. L-1
    out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], logits_to_keep=keep)
    logits = out.logits[:, :-1, :].float()
    target = labels[:, L - keep + 1:].to(logits.device)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                             ignore_index=-100, reduction="sum")
    return loss, target.ne(-100).sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="local Hugging Face model directory (the FIM base model)")
    ap.add_argument("--data", required=True, help="directory with train.jsonl and val.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", choices=["4bit", "none"], default="none")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048, help="tokens per training sequence")
    ap.add_argument("--max-prefix", type=int, default=1024, help="as [fim] max_prefix_tokens in opca-inferd")
    ap.add_argument("--max-suffix", type=int, default=256, help="as [fim] max_suffix_tokens")
    ap.add_argument("--max-extra", type=int, default=768, help="repository context tokens (inferd allows up to "
                    "max_extra_tokens; shorter here keeps sequences within --max-len)")
    ap.add_argument("--max-middle-tokens", type=int, default=256)
    ap.add_argument("--repo-name", default="repo", help="as [fim] repo_name in opca-inferd")
    ap.add_argument("--filename-prob", type=float, default=0.7, help="share of samples whose header names the file")
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="total optimizer steps instead of --epochs (the cosine schedule ends there)")
    ap.add_argument("--resume-from", metavar="CHECKPOINT",
                    help="continue an interrupted run from <out>/checkpoints/checkpoint-N (optimizer, schedule, data "
                         "order); with --max-steps the schedule is reshaped to end at that step")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, Trainer, TrainingArguments,
                              set_seed)

    set_seed(args.seed)
    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    special = special_from_tokenizer(tokenizer)
    eos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if eos_id is None or eos_id == tokenizer.unk_token_id:
        eos_id = tokenizer.eos_token_id
    tok = hf_tokenize_fn(tokenizer)
    budget = Budget(args.max_prefix, args.max_suffix, args.max_extra, args.max_len)

    def build(split):
        raw = load_jsonl(os.path.join(args.data, f"{split}.jsonl"))
        enc = [e for e in (encode(s, tok, special, eos_id, budget, args, rng) for s in raw) if e is not None]
        return raw, enc

    t0 = time.time()
    train_raw, train = build("train")
    val_raw, val = build("val")
    if not train:
        sys.exit("no usable training samples")
    print(f"samples: train {len(train)}/{len(train_raw)}, val {len(val)}/{len(val_raw)} "
          f"(tokenized in {time.time() - t0:.1f}s; mean length {sum(len(e['input_ids']) for e in train) / len(train):.0f})")

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    kwargs = {"local_files_only": True, "dtype": dtype}
    if args.quant == "4bit":
        if not cuda:
            sys.exit("--quant 4bit needs a CUDA GPU (bitsandbytes)")
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.base, **kwargs)
    model.config.use_cache = False
    gc = not args.no_gradient_checkpointing
    if args.quant == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gc)
    elif gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=TARGET_MODULES,
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    class TailLossTrainer(Trainer):
        """The loss of tail_loss_sum, normalized over the whole accumulated batch like the Trainer's own."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.model_accepts_loss_kwargs = True  # this compute_loss normalizes by num_items_in_batch itself

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss_sum, n_tokens = tail_loss_sum(model, inputs)
            n_items = num_items_in_batch if num_items_in_batch is not None else n_tokens
            loss = loss_sum / (n_items.to(loss_sum.device) if torch.is_tensor(n_items) else n_items)
            return (loss, {"loss": loss}) if return_outputs else loss

    class ListDataset(torch.utils.data.Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    steps_per_epoch = math.ceil(len(train) / (args.micro_batch * args.grad_accum))
    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "checkpoints"),
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=max(1, min(10, steps_per_epoch // 5)),
        eval_strategy="steps" if val else "no",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=bool(val),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=bf16,
        fp16=cuda and not bf16,
        optim="paged_adamw_8bit" if args.quant == "4bit" else "adamw_torch",
        group_by_length=True,
        prediction_loss_only=True,
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        use_cpu=not cuda,
    )

    # group_by_length batches similar lengths together (less padding); it reads len(item["input_ids"]).
    train_ds, val_ds = ListDataset(train), (ListDataset(val) if val else None)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=3)] if val else []
    trainer = TailLossTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                              data_collator=lambda b: left_pad_collate(b, pad_id),
                              callbacks=callbacks)
    t1 = time.time()
    result = trainer.train(resume_from_checkpoint=args.resume_from)
    train_s = time.time() - t1
    final_eval = trainer.evaluate() if val else {}

    adapter_dir = os.path.join(args.out, "adapter")
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokens_seen = sum(len(e["input_ids"]) for e in train) * result.global_step / max(1, steps_per_epoch)
    data_digest = hashlib.sha256(open(os.path.join(args.data, "train.jsonl"), "rb").read()).hexdigest()
    report = {
        "base": os.path.abspath(args.base),
        "data": os.path.abspath(args.data),
        "train_jsonl_sha256": data_digest,
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "dtype": str(dtype),
        "samples": {"train": len(train), "val": len(val)},
        "steps": result.global_step,
        "resumed_from": args.resume_from,
        # (After a resume, the Trainer's average divides by all steps, not only those run here.)
        "train_loss": result.training_loss if not args.resume_from else None,
        "last_logged_loss": next((h["loss"] for h in reversed(trainer.state.log_history) if "loss" in h), None),
        "final_eval": final_eval,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "train_seconds": round(train_s, 1),
        "tokens_per_second": round(tokens_seen / train_s, 1) if train_s > 0 else None,
        "log_history": trainer.state.log_history,
    }
    with open(os.path.join(args.out, "train_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"adapter -> {adapter_dir}  (last logged loss {report['last_logged_loss']}, eval {final_eval.get('eval_loss')}, "
          f"{train_s / 60:.1f} min)")


if __name__ == "__main__":
    main()
