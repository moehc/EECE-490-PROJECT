#!/usr/bin/env bash
# Copies a config to stdout with every model's sha256 filled from models/models.lock, so the
# service refuses to start on a modified or corrupted weight file.
#
#   scripts/fill_checksums.sh config/inferd.example.toml [models/models.lock] > config/inferd.toml
#
# In each [[models]] or [[models.lora]] table whose `path` file name appears in the lock file, the
# `sha256` key is set (or added right after `path`). Other tables are copied unchanged.
set -euo pipefail

config=${1:?usage: fill_checksums.sh <config.toml> [models.lock]}
lock=${2:-$(cd "$(dirname "$0")/.." && pwd)/models/models.lock}
[[ -f "$lock" ]] || { echo "error: $lock not found (run scripts/prepare_models.sh)" >&2; exit 1; }

awk -v lockfile="$lock" '
BEGIN {
    while ((getline line < lockfile) > 0) {
        split(line, f, /[ \t*]+/)
        digest[f[2]] = f[1]
    }
}
function flush(    i, set, path_at) {
    if (is_model && file != "" && (file in digest)) {
        set = 0; path_at = 0
        for (i = 1; i <= n; i++) {
            if (buf[i] ~ /^[ \t]*sha256[ \t]*=/) { buf[i] = "sha256 = \"" digest[file] "\""; set = 1 }
            if (buf[i] ~ /^[ \t]*path[ \t]*=/) path_at = i
        }
        for (i = 1; i <= n; i++) {
            print buf[i]
            if (!set && i == path_at) print "sha256 = \"" digest[file] "\""
        }
    } else {
        for (i = 1; i <= n; i++) print buf[i]
    }
    n = 0; file = ""
}
/^[ \t]*\[/ { flush(); is_model = ($0 ~ /^[ \t]*\[\[models(\.lora)?\]\]/) }
{
    buf[++n] = $0
    if (is_model && $0 ~ /^[ \t]*path[ \t]*=/) {
        p = $0; sub(/^[^"]*"/, "", p); sub(/".*$/, "", p)
        k = split(p, parts, "/"); file = parts[k]
    }
}
END { flush() }
' "$config"
