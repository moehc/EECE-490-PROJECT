#!/usr/bin/env bash
# M7 end to end: FIM data from your repositories -> LoRA/QLoRA training -> GGUF adapter -> base and
# adapter served by two opca-inferd processes -> evaluation and the acceptance verdict.
#
#   scripts/run_m7.sh --base-hf models/.src/qwen2.5-coder-1.5b --base-gguf models/qwen2.5-coder-1.5b-q4_k_m.gguf \
#       --repo core=/srv/git/core [--repo NAME=PATH ...] [--build build/cuda] [--work runs/m7] \
#       [--quant none|4bit] [--epochs 2] [--eval-steps 25] [--max-humaneval N] [--no-redact] [--fresh]
#       [--allow-unconfined-exec]
#
# Steps that already have their output in --work are skipped, and an interrupted training continues
# from its last checkpoint (saved every --eval-steps optimizer steps), so after a crash or a lost
# session the same command picks up where it stopped. --fresh starts over. Needs: the base model's Hugging Face directory (scripts/prepare_models.sh keeps
# it in models/.src/), its GGUF, a build with opca-inferd, opca-redact and opca-exec, Python with
# finetune/requirements.txt, and data/eval/ (scripts/fetch_eval_data.sh). Nothing is downloaded here.
# Exit status: 0 accepted, 1 not accepted, 2 error.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
base_hf="" base_gguf="" build="" work="$root/runs/m7" quant=none epochs=2 eval_steps=25 max_he=0 fresh=0 redact=1 exec_extra=()
repos=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --base-hf) base_hf=$2; shift 2 ;;
        --base-gguf) base_gguf=$2; shift 2 ;;
        --repo) repos+=("$2"); shift 2 ;;
        --build) build=$2; shift 2 ;;
        --work) work=$2; shift 2 ;;
        --quant) quant=$2; shift 2 ;;
        --epochs) epochs=$2; shift 2 ;;
        --eval-steps) eval_steps=$2; shift 2 ;;
        --max-humaneval) max_he=$2; shift 2 ;;
        --no-redact) redact=0; shift ;;
        --fresh) fresh=1; shift ;;
        --allow-unconfined-exec) exec_extra=(--allow-unconfined); shift ;;  # kernels without seccomp only
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[[ -n "$base_hf" && -n "$base_gguf" && ${#repos[@]} -gt 0 ]] || { echo "--base-hf, --base-gguf and --repo are required" >&2; exit 2; }
py=${PYTHON:-python3}
if [[ -z "$build" ]]; then  # the first build tree with opca-inferd: build/<preset>/ or build/
    for d in "$root"/build/*/ "$root"/build/; do
        if [[ -x "$d/services/inferd/opca-inferd" ]]; then build=${d%/}; break; fi
    done
fi
inferd="$build/services/inferd/opca-inferd"
redact_bin="$build/tools/opca-redact/opca-redact"
exec_bin="$build/tools/opca-exec/opca-exec"
for b in "$inferd" "$redact_bin" "$exec_bin"; do [[ -x "$b" ]] || { echo "missing $b (build the project, or pass --build)" >&2; exit 2; }; done
he="$root/data/eval/HumanEval-SingleLineInfilling.jsonl.gz"
[[ -s "$he" ]] || { echo "missing $he: run scripts/fetch_eval_data.sh on a connected machine" >&2; exit 2; }
[[ $fresh -eq 1 ]] && rm -rf "$work"
mkdir -p "$work"
log() { printf '\n== %s ==\n' "$*"; }

log "data"
if [[ ! -s "$work/data/test.jsonl" ]]; then
    args=()
    for r in "${repos[@]}"; do args+=(--repo "$r"); done
    if [[ $redact -eq 1 ]]; then args+=(--redact-bin "$redact_bin"); else args+=(--no-redact); fi
    "$py" "$root/finetune/prepare_data.py" "${args[@]}" --out "$work/data"
else
    echo "have $work/data"
fi

log "train ($quant, $epochs epochs)"
if [[ ! -s "$work/train/adapter/adapter_model.safetensors" ]]; then
    resume=()
    last=$(find "$work/train/checkpoints" -maxdepth 1 -name 'checkpoint-*' -type d 2>/dev/null | sort -t- -k2 -n | tail -n1 || true)
    if [[ -n "$last" && -s "$last/trainer_state.json" ]]; then
        echo "continuing from $last"
        resume=(--resume-from "$last")
    fi
    "$py" "$root/finetune/train_lora.py" --base "$base_hf" --data "$work/data" --out "$work/train" --quant "$quant" \
        --epochs "$epochs" --eval-steps "$eval_steps" ${resume[@]+"${resume[@]}"}
else
    echo "have $work/train/adapter"
fi

log "export"
lora="$work/opca-fim-lora.gguf"
if [[ ! -s "$lora" ]]; then
    "$py" "$root/finetune/export_gguf.py" --base "$base_hf" --adapter "$work/train/adapter" --out "$lora" | tee "$work/export.txt"
else
    echo "have $lora"
fi

log "serve base and adapter"
port_base=${OPCA_M7_PORT_BASE:-18091}
port_tuned=${OPCA_M7_PORT_TUNED:-18092}
lora_sha=$(sha256sum "$lora" | cut -d' ' -f1)
base_sha=$(sha256sum "$base_gguf" | cut -d' ' -f1)
for v in base tuned; do
    port=$port_base; [[ $v == tuned ]] && port=$port_tuned
    {
        printf 'log_level = "warn"\n[server]\nhost = "127.0.0.1"\nport = %s\nthreads = 16\n' "$port"
        printf '[security]\nseccomp = "best_effort"\n'
        # Whole prompts for every request: the cold-slot shrink is a latency measure, not part of quality.
        printf '[fim]\ncold_prefill_budget_ms = 0\n'
        printf '[[models]]\nid = "fim-%s"\nroles = ["fim", "completion"]\npath = "%s"\nsha256 = "%s"\n' "$v" "$(realpath "$base_gguf")" "$base_sha"
        printf 'slots = 4\nctx_per_slot = 4096\nkv_type = "f16"\n'
        [[ $v == tuned ]] && printf '[[models.lora]]\npath = "%s"\nscale = 1.0\nsha256 = "%s"\n' "$(realpath "$lora")" "$lora_sha"
    } > "$work/inferd-$v.toml"
done
pids=()
# shellcheck disable=SC2329  # called by the trap
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
"$inferd" --config "$work/inferd-base.toml" > "$work/inferd-base.log" 2>&1 & pids+=($!)
"$inferd" --config "$work/inferd-tuned.toml" > "$work/inferd-tuned.log" 2>&1 & pids+=($!)
for port in "$port_base" "$port_tuned"; do
    for _ in $(seq 1 300); do
        curl -sf --noproxy '*' "http://127.0.0.1:$port/health" >/dev/null && break
        sleep 1
    done
    curl -sf --noproxy '*' "http://127.0.0.1:$port/health" >/dev/null || { echo "opca-inferd on $port did not start" >&2; tail "$work"/inferd-*.log >&2; exit 2; }
done

log "evaluate"
set +e
"$py" "$root/finetune/evaluate.py" --base-url "http://127.0.0.1:$port_base" --tuned-url "http://127.0.0.1:$port_tuned" \
    --data "$work/data/test.jsonl" --humaneval "$he" --max-humaneval "$max_he" --exec-bin "$exec_bin" --out "$work/eval" \
    ${exec_extra[@]+"${exec_extra[@]}"}
status=$?
set -e
echo "report: $work/eval/report.md"
exit $status
