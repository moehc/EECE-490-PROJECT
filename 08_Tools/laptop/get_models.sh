#!/usr/bin/env bash
# Puts the laptop's models in one folder (default ~/opca-models). Run in WSL:  bash laptop/get_models.sh [DIR]
# - From Google Drive (MyDrive/opca-p3/models, downloaded on Windows to Downloads): the fine-tuned completion
#   model = qwen2.5-coder-3b-q4_k_m.gguf + opca-3b-fim-lora.gguf (and the merged file, optional).
# - From Hugging Face (setup time only; nothing is downloaded while OPCA runs): the chat model
#   Qwen2.5-Coder-3B-Instruct Q4_K_M, the smaller 1.5B-Instruct as a fallback, and the embedding model.
set -euo pipefail
dir=${1:-$HOME/opca-models}
mkdir -p "$dir"
win_dl=$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads
for f in qwen2.5-coder-3b-q4_k_m.gguf opca-3b-fim-lora.gguf opca-3b-fim-merged-q4_k_m.gguf; do
    if [[ ! -s "$dir/$f" ]]; then
        src=$(ls -t "$win_dl"/$f "$win_dl"/*/$f 2>/dev/null | head -n1 || true)
        if [[ -n "$src" ]]; then cp "$src" "$dir/$f" && echo "copied $f"; else echo "not found in Downloads: $f (download it from MyDrive/opca-p3/models)"; fi
    fi
done
get() {  # repo file [local name]
    local dest="$dir/${3:-$2}"
    [[ -s "$dest" ]] && { echo "have $(basename "$dest")"; return; }
    curl --fail --location --retry 3 -o "$dest.part" "https://huggingface.co/$1/resolve/main/$2" && mv "$dest.part" "$dest"
}
get Qwen/Qwen2.5-Coder-3B-Instruct-GGUF qwen2.5-coder-3b-instruct-q4_k_m.gguf
get Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
get Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-Q8_0.gguf qwen3-embedding-0.6b-q8_0.gguf
(cd "$dir" && sha256sum -- *.gguf | tee models.lock)
