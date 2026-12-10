#!/usr/bin/env bash
# EECE 490 demo: ide/try-local.sh adapted to the laptop GPU (RTX 4070 Laptop, 8 GB, WSL2). The fine-tuned
# Qwen2.5-Coder-3B (Q4_K_M + LoRA adapter) serves completion on the GPU, an optional chat model too,
# behind the TLS gateway with its own CA, certificate and developer key. Nothing is downloaded at run time.
# Build first with laptop/setup_wsl.sh (cuda preset).
#
#   laptop/opca-laptop.sh --model qwen2.5-coder-3b-q4_k_m.gguf --lora opca-3b-fim-lora.gguf [--chat CHAT.gguf]
#   laptop/opca-laptop.sh --status | --stop
#
# Options: --port N (gateway, default 8443), --threads N (CPU threads for the model), --state DIR
# (default ~/.opca-local: keys, certificates, configs, logs, the audit log).
# In WSL the CA certificate and the settings are also copied to %USERPROFILE%\.opca on Windows, and
# VS Code on Windows reaches the gateway at https://127.0.0.1:<port> (WSL forwards localhost).
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
state="$HOME/.opca-laptop"
model="" lora="" chat="" port=8443 threads="" mode=start
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) model=$(realpath -m "$2"); shift 2 ;;
        --lora) lora=$(realpath -m "$2"); shift 2 ;;
        --chat) chat=$(realpath -m "$2"); shift 2 ;;
        --port) port=$2; shift 2 ;;
        --threads) threads=$2; shift 2 ;;
        --state) state=$2; shift 2 ;;
        --build-only) mode=build; shift ;;
        --stop) mode=stop; shift ;;
        --status) mode=status; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done
build="$root/build/cuda"   # the cuda preset (laptop/setup_wsl.sh)
bin_inferd="$build/services/inferd/opca-inferd"
bin_gateway="$build/services/gateway/opca-gatewayd"
bin_keys="$build/tools/opca-keys/opca-keys"
bin_ca="$build/tools/opca-ca/opca-ca"
iport=$((port + 10000))   # opca-inferd, loopback only
mport=$((port + 11000))   # gateway health/metrics, loopback only

stop() {
    for p in gateway inferd; do
        if [[ -s "$state/$p.pid" ]] && kill -0 "$(cat "$state/$p.pid")" 2>/dev/null; then
            kill "$(cat "$state/$p.pid")" && echo "stopped $p"
        fi
        rm -f "$state/$p.pid"
    done
}
healthy() { curl -sf --noproxy '*' "$1" >/dev/null 2>&1; }

case "$mode" in
    stop) stop; exit 0 ;;
    status)
        healthy "http://127.0.0.1:$iport/health" && echo "opca-inferd: up (127.0.0.1:$iport)" || echo "opca-inferd: down"
        healthy "http://127.0.0.1:$mport/health" && echo "gateway: up (https://127.0.0.1:$port)" || echo "gateway: down"
        exit 0 ;;
esac

# ---- built by laptop/setup_wsl.sh ----
for b in "$bin_inferd" "$bin_gateway" "$bin_keys" "$bin_ca"; do [[ -x "$b" ]] || { echo "missing $b: run laptop/setup_wsl.sh" >&2; exit 2; }; done
if [[ $mode == build ]]; then echo "built in $build"; exit 0; fi
[[ -n "$model" ]] || { echo "--model is required (the completion model, e.g. qwen2.5-coder-1.5b-q4_k_m.gguf)" >&2; exit 2; }
[[ -s "$model" ]] || { echo "model not found: $model" >&2; exit 2; }
[[ -z "$lora" || -s "$lora" ]] || { echo "adapter not found: $lora" >&2; exit 2; }
[[ -z "$chat" || -s "$chat" ]] || { echo "chat model not found: $chat" >&2; exit 2; }
command -v curl >/dev/null || { echo "missing curl: sudo apt install -y curl" >&2; exit 2; }
if [[ -z "$threads" ]]; then threads=$(( $(nproc) / 2 )); (( threads >= 2 )) || threads=2; fi

stop >/dev/null
umask 077
mkdir -p "$state/pki"
cd "$state"

# ---- certificates and keys (created once, kept across restarts) ----
[[ -s pki/ca.pem ]] || "$bin_ca" init --dir pki --cn "OPCA local CA" >/dev/null
[[ -s pki/gateway.pem ]] || "$bin_ca" server --dir pki --name gateway --san IP:127.0.0.1 --san DNS:localhost >/dev/null
if [[ ! -s dev.key ]]; then
    rm -f users.keys
    "$bin_keys" new dev --file users.keys | grep -o 'opca_[0-9a-f]\{64\}' > dev.key
fi
if [[ ! -s inferd-gateway.key ]]; then
    rm -f inferd.keys
    "$bin_keys" new gateway --forward-scope --file inferd.keys | grep -o 'opca_[0-9a-f]\{64\}' > inferd-gateway.key
fi

# ---- configuration ----
echo "checking the model's SHA-256 (opca-inferd verifies it at every start)"
model_sha=$(sha256sum "$model" | cut -d' ' -f1)
{
    printf 'log_level = "info"\n[server]\nhost = "127.0.0.1"\nport = %d\nthreads = 16\napi_key_file = "%s"\n' "$iport" "$state/inferd.keys"
    printf '[security]\nseccomp = "best_effort"\n[fim]\nmax_extra_tokens = 1024\n'
    printf '[[models]]\nid = "opca-3b-fim"\nroles = ["fim", "completion"]\npath = "%s"\nsha256 = "%s"\n' "$model" "$model_sha"
    printf 'n_gpu_layers = -1\nslots = 2\nctx_per_slot = 4096\nkv_type = "q8_0"\nflash_attn = "auto"\n'
    if [[ -n "$lora" ]]; then
        printf '[[models.lora]]\npath = "%s"\nscale = 1.0\nsha256 = "%s"\n' "$lora" "$(sha256sum "$lora" | cut -d' ' -f1)"
    fi
    if [[ -n "$chat" ]]; then
        printf '[[models]]\nid = "chat"\nroles = ["chat", "review"]\npath = "%s"\nsha256 = "%s"\n' "$chat" "$(sha256sum "$chat" | cut -d' ' -f1)"
        printf 'n_gpu_layers = -1\nslots = 2\nctx_per_slot = 8192\nkv_type = "q8_0"\nflash_attn = "auto"\n'
    fi
} > inferd.toml
cat > gateway.toml <<EOF
[server]
host = "127.0.0.1"
port = $port
threads = 32
[server.tls]
enabled = true
cert_file = "$state/pki/gateway.pem"
key_file = "$state/pki/gateway-key.pem"
client_ca_file = "$state/pki/ca.pem"
[auth]
mode = "key_or_cert"          # llama.vscode sends a key and no client certificate
key_file = "$state/users.keys"
[audit]
path = "$state/audit.jsonl"
[metrics]
host = "127.0.0.1"
port = $mport
[security]
sandbox = "best_effort"
[log]
level = "info"
json = false
[[backends]]
name = "local"
url = "http://127.0.0.1:$iport"
roles = ["completion", "chat"]
api_key_file = "$state/inferd-gateway.key"
EOF
"$bin_inferd" --check-config inferd.toml >/dev/null
"$bin_gateway" --check-config gateway.toml >/dev/null

# ---- start ----
wait_for() {  # url seconds name log
    for _ in $(seq 1 "$2"); do healthy "$1" && return 0; sleep 1; done
    echo "$3 did not become healthy; last lines of $4:" >&2
    tail -n 20 "$4" >&2
    stop
    exit 1
}
nohup "$bin_inferd" --config inferd.toml > inferd.log 2>&1 &
echo $! > inferd.pid
wait_for "http://127.0.0.1:$iport/health" 180 opca-inferd inferd.log
nohup "$bin_gateway" --config gateway.toml > gateway.log 2>&1 &
echo $! > gateway.pid
wait_for "http://127.0.0.1:$mport/health" 30 opca-gatewayd gateway.log
echo "running: gateway https://127.0.0.1:$port -> opca-inferd 127.0.0.1:$iport (GPU${lora:+, with the adapter}${chat:+, with chat})"

echo
"$root/ide/check/opca-check.sh" --url "https://127.0.0.1:$port" --ca pki/ca.pem --key-file dev.key --no-chat --runs 3 || true

# ---- VS Code settings ----
ca_for_vscode="$state/pki/ca.pem"
out_dir="$state"
if grep -qi microsoft /proc/version 2>/dev/null && command -v powershell.exe >/dev/null 2>&1; then
    winprofile=$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' 2>/dev/null | tr -d '\r')
    if [[ -n "$winprofile" ]]; then
        out_dir="$(wslpath -u "$winprofile")/.opca"
        mkdir -p "$out_dir"
        cp pki/ca.pem "$out_dir/opca-local-ca.pem"
        ca_for_vscode="${winprofile//\\//}/.opca/opca-local-ca.pem"
    fi
fi
cat > "$out_dir/vscode-settings.json" <<EOF
{
    "llama-vscode.endpoint": "https://127.0.0.1:$port",
    "llama-vscode.api_key": "$(cat dev.key)",
    "llama-vscode.self_signed_certificate": "$ca_for_vscode",
    "llama-vscode.n_predict": 64,
    "llama-vscode.t_max_predict_ms": 1500,
    "llama-vscode.max_parallel_completions": 1,
    "llama-vscode.endpoint_chat": "",
    "llama-vscode.endpoint_tools": "",
    "llama-vscode.endpoint_embeddings": "",
    "llama-vscode.launch_completion": "",
    "llama-vscode.launch_chat": "",
    "llama-vscode.launch_embeddings": "",
    "llama-vscode.launch_tools": "",
    "llama-vscode.ask_install_llamacpp": false,
    "chat.disableAIFeatures": true,
    "github.copilot.enable": { "*": false },
    "github.copilot.nextEditSuggestions.enabled": false
}
EOF
echo
echo "VS Code (llama.vscode extension): add these lines to your user settings.json"
echo "(Ctrl+Shift+P -> '>Preferences: Open User Settings (JSON)'). Also saved in $out_dir/vscode-settings.json"
echo "The last three lines switch off VS Code's built-in Copilot, which would otherwise add its own"
echo "suggestions next to OPCA's (and send the code to GitHub)."
echo
cat "$out_dir/vscode-settings.json"
echo
echo "Every request appears in $state/audit.jsonl (user 'dev', endpoint 'infill', latency, token counts; no code)."
echo "Stop with: laptop/opca-laptop.sh --stop"
