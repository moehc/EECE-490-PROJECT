#!/usr/bin/env python3
"""Converts a PEFT LoRA adapter to a GGUF adapter for opca-inferd, with llama.cpp's own converter
from the pinned llama.cpp source the service is built from.

    python3 finetune/export_gguf.py --base models/.src/qwen2.5-coder-1.5b --adapter runs/fim-lora/adapter \\
        --out models/lora/opca-fim-lora.gguf

Prints the [[models.lora]] block (with the SHA-256 opca-inferd verifies at load) for the config.
The adapter stays separate from the base weights: llama.cpp applies it at load time on top of the
quantized base, and removing the block from the config returns to the base model.
"""

import argparse
import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def llama_source():
    """The vendored llama.cpp tree, or the one a CMake build fetched."""
    candidates = [os.path.join(ROOT, "third_party", "llama_cpp")]
    build = os.path.join(ROOT, "build")
    if os.path.isdir(build):
        for d in sorted(os.listdir(build)):
            candidates.append(os.path.join(build, d, "_deps", "llama_cpp-src"))
    for c in candidates:
        if os.path.isfile(os.path.join(c, "convert_lora_to_gguf.py")):
            return c
    sys.exit("llama.cpp sources not found: run scripts/vendor_deps.sh or build the project once")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the Hugging Face base model directory the adapter was trained on")
    ap.add_argument("--adapter", required=True, help="PEFT adapter directory (train_lora.py <out>/adapter)")
    ap.add_argument("--out", required=True, help="output .gguf file")
    ap.add_argument("--outtype", default="f16", choices=["f16", "bf16", "f32", "q8_0"])
    ap.add_argument("--scale", type=float, default=1.0, help="scale written into the config block")
    args = ap.parse_args()

    src = llama_source()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               PYTHONPATH=os.path.join(src, "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    cmd = [sys.executable, os.path.join(src, "convert_lora_to_gguf.py"), "--base", args.base, "--outfile", args.out,
           "--outtype", args.outtype, args.adapter]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        sys.exit(r.returncode)
    digest = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    size = os.path.getsize(args.out)
    print(f"\n{args.out}: {size / 1e6:.1f} MB, sha256 {digest}\n")
    print("Add to the FIM model in the opca-inferd config:\n")
    print("[[models.lora]]")
    print(f'path = "{os.path.abspath(args.out)}"')
    print(f"scale = {args.scale}")
    print(f'sha256 = "{digest}"')


if __name__ == "__main__":
    main()
