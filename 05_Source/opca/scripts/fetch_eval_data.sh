#!/usr/bin/env bash
# Downloads the public benchmark used by the fine-tuning evaluation (M7) and checks its digests.
# Run once on a machine with internet access (or in Colab); copy data/eval/ to the air-gapped host.
#
#   scripts/fetch_eval_data.sh [--out DIR]
#
# HumanEval infilling (Bavarian et al., "Efficient Training of Language Models to Fill in the
# Middle", 2022), github.com/openai/human-eval-infilling, MIT license, pinned commit below.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/data/eval"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) out=$2; shift 2 ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
COMMIT=88062ff9859c875d04db115b698ed4b0f0395170
base="https://raw.githubusercontent.com/openai/human-eval-infilling/$COMMIT"
mkdir -p "$out"
fetch() {  # path-in-repo sha256
    local name dest
    name=$(basename "$1")
    dest="$out/$name"
    if [[ ! -s "$dest" ]]; then
        echo "download $1"
        curl --fail --location --retry 3 --silent --show-error --output "$dest.part" "$base/$1"
        mv "$dest.part" "$dest"
    fi
    echo "$2  $dest" | sha256sum --check --quiet || { echo "digest mismatch: $dest" >&2; rm -f "$dest"; exit 1; }
    echo "ok       $dest"
}
fetch data/HumanEval-SingleLineInfilling.jsonl.gz 1277073e7ddce163ef68598c2bca777f688a53df99422f097e37362090f88e1f
fetch data/HumanEval-MultiLineInfilling.jsonl.gz 2f341612eee1d35da1357a4f365e0c0b3ba6e2b62eb491e88aaefa4855af0349
fetch LICENSE bcba3de214851cce46ed5af42d6698044616eeace887c3231bc7a20474ab639e
