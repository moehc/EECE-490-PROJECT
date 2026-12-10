#!/usr/bin/env python3
"""A tiny Qwen2 model with the Qwen FIM special tokens, for testing the fine-tuning pipeline end to end
without downloading anything: Hugging Face directory (for training and adapter export) and the
matching GGUF (for opca-inferd).

    python3 finetune/smoke/make_tiny_base.py --corpus . --out /tmp/tiny-base

The tokenizer is a byte-level BPE trained on --corpus (with Qwen2's pre-tokenizer split). llama.cpp's
converter recognizes tokenizers by a hash of known vocabularies; this one is new, so the converter
is told it uses the qwen2 pre-tokenizer (which is how it was built). Weights are random: the smoke
test checks mechanics (shapes, layout, adapter loading, the evaluation harness), not quality.
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QWEN2_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+"
               r"|\s+(?!\S)|\s+")
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
            "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"]

CONVERT_WRAPPER = r'''
import sys
sys.path[:0] = [{src!r}, {gguf!r}]
import conversion.base as base
base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "qwen2"
import convert_hf_to_gguf
sys.argv = ["convert_hf_to_gguf.py", {model!r}, "--outtype", "f32", "--outfile", {out!r}]
convert_hf_to_gguf.main()
'''


def corpus_texts(root, limit_bytes=4_000_000):
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith((".", "build", "third_party", "_deps"))]
        for f in sorted(filenames):
            if f.endswith((".cpp", ".hpp", ".h", ".c", ".py", ".sh", ".md")):
                try:
                    t = open(os.path.join(dirpath, f), encoding="utf-8").read()
                except (OSError, UnicodeDecodeError):
                    continue
                total += len(t)
                yield t
                if total > limit_bytes:
                    return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=ROOT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=2048)
    args = ap.parse_args()

    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    import torch

    hf_dir = os.path.join(args.out, "hf")
    os.makedirs(hf_dir, exist_ok=True)
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN2_SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator(corpus_texts(args.corpus), trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|endoftext|>",
                                  additional_special_tokens=SPECIALS[1:])
    tok.save_pretrained(hf_dir)

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                      tie_word_embeddings=True, bos_token_id=None, eos_token_id=tok.convert_tokens_to_ids("<|endoftext|>"),
                      torch_dtype="float32")
    Qwen2ForCausalLM(cfg).save_pretrained(hf_dir, safe_serialization=True)

    src = os.path.join(ROOT, "third_party", "llama_cpp")
    gguf_out = os.path.join(args.out, "tiny-base-f32.gguf")
    code = CONVERT_WRAPPER.format(src=src, gguf=os.path.join(src, "gguf-py"), model=hf_dir, out=gguf_out)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
    print(f"tiny base: {hf_dir} and {gguf_out} (vocab {len(tok)})")


if __name__ == "__main__":
    main()
