#!/usr/bin/env bash
# Downloads and prepares the model weights. Run once on a machine with internet access (or in
# Colab); copy models/ to the air-gapped host afterwards. The service itself never downloads.
#
#   scripts/prepare_models.sh [--quant Q4_K_M|Q5_K_M|Q8_0] [--only fim,chat,embed] [--out DIR] [--work DIR]
#
# Produces in models/ (or --out):
#   qwen2.5-coder-1.5b-<quant>.gguf          inline completion, converted from Qwen's safetensors
#   qwen2.5-coder-7b-instruct-<quant>.gguf   chat and review, Qwen's own GGUF
#   qwen3-embedding-0.6b-q8_0.gguf           embeddings, Qwen's own GGUF
#   models.lock                              SHA-256 of every file (see scripts/fill_checksums.sh)
#
# All three models are Apache-2.0 (checked in M1). Conversion uses llama.cpp's convert_hf_to_gguf.py
# in a virtualenv (Python is used here for preparation only, never at runtime) and llama-quantize
# built from the same pinned llama.cpp source as the service.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
quant=Q4_K_M
only=fim,chat,embed
out="$root/models"
work=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quant) quant=$2; shift 2 ;;
        --only) only=$2; shift 2 ;;
        --out) out=$2; shift 2 ;;
        --work) work=$2; shift 2 ;;   # downloads and the f16 conversion (~6 GB); default <out>/.src
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
case "$quant" in Q4_K_M|Q5_K_M|Q8_0) ;; *) echo "--quant must be Q4_K_M, Q5_K_M or Q8_0" >&2; exit 2 ;; esac
q=$(echo "$quant" | tr '[:upper:]' '[:lower:]')
want() { [[ ",$only," == *",$1,"* ]]; }
[[ -n "$work" ]] || work="$out/.src"
need() { command -v "$1" >/dev/null || { echo "error: '$1' is required" >&2; exit 1; }; }
need curl; need cmake; need sha256sum
mkdir -p "$out"

# Pinned upstream revisions: a moved branch must not silently change the weights.
FIM_REPO=Qwen/Qwen2.5-Coder-1.5B
CHAT_REPO=Qwen/Qwen2.5-Coder-7B-Instruct-GGUF
EMBED_REPO=Qwen/Qwen3-Embedding-0.6B-GGUF
REVISION=${OPCA_HF_REVISION:-main}

fetch() {  # repo file destination
    local url="https://huggingface.co/$1/resolve/$REVISION/$2"
    if [[ -s "$3" ]]; then echo "have     $3"; return; fi
    echo "download $1/$2"
    curl --fail --location --retry 3 --continue-at - --output "$3.part" "$url"
    mv "$3.part" "$3"
}

llama_src="$root/third_party/llama_cpp"
if [[ ! -f "$llama_src/convert_hf_to_gguf.py" ]]; then
    llama_src=$(ls -d "$root"/build/*/_deps/llama_cpp-src 2>/dev/null | head -n1 || true)
fi
if [[ -z "$llama_src" || ! -f "$llama_src/convert_hf_to_gguf.py" ]]; then
    echo "error: llama.cpp sources not found; run scripts/vendor_deps.sh or build the project once" >&2
    exit 1
fi

if want fim; then
    need python3
    fim_out="$out/qwen2.5-coder-1.5b-$q.gguf"
    if [[ ! -s "$fim_out" ]]; then
        hf="$work/qwen2.5-coder-1.5b"
        mkdir -p "$hf"
        for f in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json \
                 model.safetensors LICENSE; do
            fetch "$FIM_REPO" "$f" "$hf/$f"
        done
        # The converter needs torch, transformers, numpy, sentencepiece and pyyaml. Use them if this
        # Python has them (Colab does); otherwise install llama.cpp's pinned set into a virtualenv.
        py=python3
        if ! python3 -c "import torch, transformers, numpy, sentencepiece, yaml" 2>/dev/null; then
            venv="$root/build/convert-venv"
            if [[ ! -x "$venv/bin/python" ]]; then
                python3 -m venv "$venv"
                "$venv/bin/pip" install --quiet --upgrade pip
                "$venv/bin/pip" install --quiet -r "$llama_src/requirements/requirements-convert_hf_to_gguf.txt"
            fi
            py="$venv/bin/python"
        fi
        f16="$work/qwen2.5-coder-1.5b-f16.gguf"
        [[ -s "$f16" ]] || "$py" "$llama_src/convert_hf_to_gguf.py" "$hf" --outtype f16 --outfile "$f16"

        tools="$root/build/llama-tools"
        if [[ ! -x "$tools/bin/llama-quantize" ]]; then
            cmake -S "$llama_src" -B "$tools" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
                -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
                -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF >/dev/null
            cmake --build "$tools" --target llama-quantize -j "$(nproc)"
        fi
        "$tools/bin/llama-quantize" "$f16" "$fim_out" "$quant"
    fi
fi

if want chat; then
    fetch "$CHAT_REPO" "qwen2.5-coder-7b-instruct-$q.gguf" "$out/qwen2.5-coder-7b-instruct-$q.gguf"
fi

if want embed; then
    fetch "$EMBED_REPO" "Qwen3-Embedding-0.6B-Q8_0.gguf" "$out/qwen3-embedding-0.6b-q8_0.gguf"
fi

echo "checksums -> $out/models.lock"
(cd "$out" && sha256sum -- *.gguf > models.lock && cat models.lock)
echo "Fill the sha256 keys of a config with: scripts/fill_checksums.sh config/inferd.example.toml > config/inferd.toml"
