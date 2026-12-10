#!/usr/bin/env bash
# Laptop measurements for the EECE 490 report (Section 4.6): GPU memory and latency of the fine-tuned
# Qwen2.5-Coder-3B served by opca-inferd on this machine's GPU, with opca-bench (the M2 benchmark).
#
#   laptop/measure.sh --models DIR [--opca DIR] [--out DIR]
#
# DIR must hold: qwen2.5-coder-3b-q4_k_m.gguf, opca-3b-fim-lora.gguf (both from MyDrive/opca-p3/models)
# and, for the chat configuration, qwen2.5-coder-3b-instruct-q4_k_m.gguf (laptop/get_models.sh).
# Optional: qwen2.5-coder-1.5b-instruct-q4_k_m.gguf (fallback chat model), qwen3-embedding-0.6b-q8_0.gguf.
#
# Configurations, one opca-inferd at a time on 127.0.0.1:8081:
#   fim3b        the 3B base, completion only
#   fim3b-lora   the 3B base + the fine-tuned adapter (what the assistant serves)
#   full         3B + adapter for completion, 3B-Instruct for chat, embeddings on the CPU (if the files exist)
#   cpu-fim3b-lora the same completion model on the CPU only (n_gpu_layers = 0), as on a machine without a GPU
#   full-1.5chat same with the 1.5B-Instruct chat model (only if the 3B-Instruct does not fit)
# For each: GPU memory before/after start (nvidia-smi), then opca-bench. Output: OUT/summary.csv, OUT/*.json,
# OUT/vram.csv, OUT/nvidia-smi.txt. Close other GPU programs (browsers, games, wallpaper engines) first.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
opca="$here/.."; models=""; out="$here/results-$(date +%Y%m%d-%H%M)"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --models) models=$(realpath "$2"); shift 2 ;;
        --opca) opca=$(realpath "$2"); shift 2 ;;
        --out) out=$2; shift 2 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[[ -n "$models" ]] || { echo "--models DIR is required" >&2; exit 2; }
bin="$opca/build/cuda/services/inferd/opca-inferd"
bench="$opca/build/cuda/tools/opca-bench/opca-bench"
[[ -x "$bin" && -x "$bench" ]] || { echo "build first: laptop/setup_wsl.sh" >&2; exit 2; }
fim="$models/qwen2.5-coder-3b-q4_k_m.gguf"; lora="$models/opca-3b-fim-lora.gguf"
chat3="$models/qwen2.5-coder-3b-instruct-q4_k_m.gguf"; chat15="$models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
embed="$models/qwen3-embedding-0.6b-q8_0.gguf"
[[ -s "$fim" && -s "$lora" ]] || { echo "missing $fim or $lora" >&2; exit 2; }
mkdir -p "$out"; cd "$out" || exit 2
nvidia-smi > nvidia-smi.txt
gpu_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' '; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
echo "config,gpu_MiB_before,gpu_MiB_after,gpu_MiB_used_by_opca" > vram.csv

model_block() {  # id roles path slots ctx gpu_layers [lora]
    printf '[[models]]\nid = "%s"\nroles = %s\npath = "%s"\nsha256 = "%s"\n' "$1" "$2" "$3" "$(sha "$3")"
    printf 'slots = %s\nctx_per_slot = %s\nkv_type = "q8_0"\nn_gpu_layers = %s\nflash_attn = "auto"\n' "$4" "$5" "$6"
    [[ -n "${7:-}" ]] && printf '[[models.lora]]\npath = "%s"\nscale = 1.0\nsha256 = "%s"\n' "$7" "$(sha "$7")"
    return 0
}
config() {  # name -> NAME.toml
    local name=$1
    {
        printf 'log_level = "info"\n[server]\nhost = "127.0.0.1"\nport = 8081\nthreads = 16\n'
        printf '[security]\nseccomp = "best_effort"\n'
        case "$name" in
            fim3b) model_block fim3b '["fim", "completion"]' "$fim" 2 4096 -1 ;;
            fim3b-lora) model_block fim3b-lora '["fim", "completion"]' "$fim" 2 4096 -1 "$lora" ;;
            cpu-fim3b-lora) model_block cpu-fim3b-lora '["fim", "completion"]' "$fim" 1 4096 0 "$lora" ;;
            full|full-1.5chat)
                model_block fim3b-lora '["fim", "completion"]' "$fim" 2 4096 -1 "$lora"
                if [[ $name == full ]]; then model_block chat '["chat", "review"]' "$chat3" 2 8192 -1
                else model_block chat '["chat", "review"]' "$chat15" 2 8192 -1; fi
                if [[ -s "$embed" ]]; then
                    model_block embed '["embed"]' "$embed" 2 512 0
                    printf 'embedding = true\nmax_input_tokens = 512\n'
                fi ;;
        esac
    } > "$name.toml"
}
server=""
stop() { [[ -n "$server" ]] && kill "$server" 2>/dev/null && wait "$server" 2>/dev/null; server=""; sleep 3; }
trap stop EXIT
start() {  # name
    stop
    local before; before=$(gpu_mib)
    "$bin" --config "$1.toml" > "inferd-$1.log" 2>&1 & server=$!
    for _ in $(seq 1 300); do
        curl -sf --noproxy '*' http://127.0.0.1:8081/health >/dev/null && break
        kill -0 "$server" 2>/dev/null || { echo "opca-inferd ($1) stopped; see inferd-$1.log"; tail -n 15 "inferd-$1.log"; server=""; return 1; }
        sleep 1
    done
    sleep 5
    local after; after=$(gpu_mib)
    echo "$1,$before,$after,$((after - before))" >> vram.csv
    echo "== $1: GPU memory $before -> $after MiB (opca-inferd uses $((after - before)) MiB)"
}
run() {  # label name args...
    local label=$1 name=$2; shift 2
    "$bench" --url http://127.0.0.1:8081 --report "$label-$name.json" "$@" | tail -n 12
}
fim_suite() {
    run "$1" fim-1dev --mode fim --concurrency 1 --requests 60
    run "$1" fim-1dev-full64 --mode fim --concurrency 1 --requests 30 --n-predict 64 --ignore-eos
    run "$1" fim-3dev --mode fim --concurrency 3 --requests 40
}
for c in fim3b fim3b-lora; do config $c; start $c && fim_suite $c; done
# The same fine-tuned 3B on the CPU only (no GPU), for machines without one: one developer, fewer requests.
config cpu-fim3b-lora
if start cpu-fim3b-lora; then
    run cpu-fim3b-lora fim-1dev --mode fim --concurrency 1 --requests 20
    run cpu-fim3b-lora fim-1dev-full64 --mode fim --concurrency 1 --requests 10 --n-predict 64 --ignore-eos
fi
if [[ -s "$chat3" ]]; then
    config full
    if start full; then
        fim_suite full
        run full chat-1 --mode chat --concurrency 1 --requests 4
        run full mixed-1dev --mode mixed --concurrency 1 --duration-s 90 --typing-interval-ms 600 --burst-s 20 --pause-s 20 --chat-interval-s 30
    elif [[ -s "$chat15" ]]; then
        echo "the 3B chat model did not fit next to the completion model; trying the 1.5B-Instruct"
        config full-1.5chat
        start full-1.5chat && { fim_suite full-1.5chat; run full-1.5chat chat-1 --mode chat --concurrency 1 --requests 4; }
    fi
fi
stop
python3 - <<'EOF'
import csv, glob, json, os
rows = []
vram = {r['config']: r for r in csv.DictReader(open('vram.csv'))}
for p in sorted(glob.glob('*.json')):
    label, name = os.path.basename(p)[:-5].split('-', 1) if p.count('-') else (p, '')
    for cfg in vram:
        if os.path.basename(p).startswith(cfg + '-'):
            label, name = cfg, os.path.basename(p)[len(cfg) + 1:-5]
    rep = json.load(open(p))
    row = {'config': label, 'run': name, 'opca_gpu_MiB': vram.get(label, {}).get('gpu_MiB_used_by_opca')}
    if 'fim' in rep:
        f = rep['fim']
        row.update(fim_ok=f"{f['ok']}/{f['requests']}", fim_ttft_p50=f['ttft_ms']['p50'], fim_ttft_p95=f['ttft_ms']['p95'],
                   fim_total_p50=f['total_ms']['p50'], fim_total_p95=f['total_ms']['p95'], fim_tokens_p50=f['tokens_per_request']['p50'])
    if 'chat' in rep:
        c = rep['chat']
        row.update(chat_ok=f"{c['ok']}/{c['requests']}", chat_ttft_p50=c['ttft_ms']['p50'], chat_ttft_p95=c['ttft_ms']['p95'],
                   chat_tps_p50=c['decode_tokens_per_s']['p50'], chat_tps_min=c['decode_tokens_per_s']['min'])
    for key, t in zip(['target_ttft', 'target_total64', 'target_chat'], rep.get('targets', [])):
        if t['result'] != 'not measured':
            row[key] = f"{t['result']} ({t['measured']})"
    rows.append(row)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('config', 'run', 'opca_gpu_MiB'), k))
with open('summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(open('summary.csv').read())
EOF
echo "results in $out (send the whole folder)"
