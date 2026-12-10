#!/usr/bin/env bash
# A private OPCA endpoint on this machine (Linux, or Ubuntu in WSL2 on Windows) for trying the IDE
# integration: opca-inferd on the CPU with the completion model (and optionally the fine-tuned LoRA
# adapter) behind the TLS gateway, with its own certificate authority, a server certificate for
# 127.0.0.1 and one developer key. Nothing is downloaded at run time.
#
#   ide/try-local.sh --build-only                                     build the four binaries (15-25 min)
#   ide/try-local.sh --model MODEL.gguf [--lora ADAPTER.gguf]         start, self-check, print VS Code settings
#   ide/try-local.sh --status | --stop
#
# Options: --port N (gateway, default 8443), --threads N (CPU threads for the model), --state DIR
# (default ~/.opca-local: keys, certificates, configs, logs, the audit log).
# In WSL the CA certificate and the settings are also copied to %USERPROFILE%\.opca on Windows, and
# VS Code on Windows reaches the gateway at https://127.0.0.1:<port> (WSL forwards localhost).
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
state="$HOME/.opca-local"
model="" lora="" port=8443 threads="" mode=start
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) model=$(realpath -m "$2"); shift 2 ;;
        --lora) lora=$(realpath -m "$2"); shift 2 ;;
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
build="$root/build/cpu"   # the cpu preset; an existing plain build/ tree is used if that is where the binaries are
if [[ ! -x "$build/services/inferd/opca-inferd" && -x "$root/build/services/inferd/opca-inferd" ]]; then build="$root/build"; fi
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

# ---- build what is missing ----
if [[ ! -x "$bin_inferd" || ! -x "$bin_gateway" || ! -x "$bin_keys" || ! -x "$bin_ca" ]]; then
    for t in cmake ninja g++ git; do command -v "$t" >/dev/null || { echo "missing $t: sudo apt install -y build-essential cmake ninja-build git libssl-dev libsqlite3-dev" >&2; exit 2; }; done
    echo "building opca-inferd, opca-gatewayd, opca-keys, opca-ca (first time: 15-25 min)"
    (cd "$root" && cmake --preset cpu -DOPCA_BUILD_TESTS=OFF >/dev/null && \
        cmake --build --preset cpu --target opca-inferd opca-gatewayd opca-keys opca-ca)
fi
if [[ $mode == build ]]; then echo "built in $build"; exit 0; fi
[[ -n "$model" ]] || { echo "--model is required (the completion model, e.g. qwen2.5-coder-1.5b-q4_k_m.gguf)" >&2; exit 2; }
[[ -s "$model" ]] || { echo "model not found: $model" >&2; exit 2; }
[[ -z "$lora" || -s "$lora" ]] || { echo "adapter not found: $lora" >&2; exit 2; }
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
    printf '[[models]]\nid = "qwen2.5-coder-1.5b"\nroles = ["fim", "completion"]\npath = "%s"\nsha256 = "%s"\n' "$model" "$model_sha"
    printf 'n_gpu_layers = 0\nslots = 2\nctx_per_slot = 4096\nkv_type = "f16"\nthreads = %d\n' "$threads"
    if [[ -n "$lora" ]]; then
        printf '[[models.lora]]\npath = "%s"\nscale = 1.0\nsha256 = "%s"\n' "$lora" "$(sha256sum "$lora" | cut -d' ' -f1)"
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
roles = ["completion"]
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
echo "running: gateway https://127.0.0.1:$port -> opca-inferd 127.0.0.1:$iport (${lora:+with the adapter, }$threads threads)"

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
echo "Stop with: ide/try-local.sh --stop"
