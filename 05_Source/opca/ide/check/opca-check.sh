#!/usr/bin/env bash
# opca-check.sh — checks a workstation against the OPCA gateway before an IDE is pointed at it.
#
# It sends the same requests the IDE extensions send (llama.vscode /infill, Continue /completion and
# chat) over TLS with your credentials, and reports what works and how long it takes. Nothing is sent
# anywhere but the gateway URL you give, and the key never appears on a command line (curl reads it
# from a 0600 temporary file).
#
# Usage:
#   OPCA_API_KEY=opca_... ./opca-check.sh --url https://opca.internal:8443 --ca ~/.opca/ca.pem
#   ./opca-check.sh --url https://opca.internal:8443 --ca ca.pem --key-file ~/.opca/key \
#                   --cert ~/.opca/client.pem --cert-key ~/.opca/client-key.pem
#
# Options:
#   --url URL          gateway base URL (required)
#   --ca FILE          CA certificate that signed the gateway's certificate (default: the OS trust store)
#   --key-file FILE    file holding the API key (default: $OPCA_API_KEY)
#   --cert FILE        client certificate (auth modes cert, key_or_cert, key_and_cert)
#   --cert-key FILE    the client certificate's private key
#   --runs N           timed inline completions (default 5)
#   --no-chat          skip the chat check (the chat model may be on a slower backend)
#
# Exit status: the number of failed checks (0 = ready).

set -u

url="" ca="" key_file="" cert="" cert_key="" runs=5 chat=1
while [ $# -gt 0 ]; do
    case "$1" in
        --url) url="$2"; shift 2 ;;
        --ca) ca="$2"; shift 2 ;;
        --key-file) key_file="$2"; shift 2 ;;
        --cert) cert="$2"; shift 2 ;;
        --cert-key) cert_key="$2"; shift 2 ;;
        --runs) runs="$2"; shift 2 ;;
        --no-chat) chat=0; shift ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 64 ;;
    esac
done
[ -n "$url" ] || { echo "--url is required (see --help)" >&2; exit 64; }
url="${url%/}"
case "$url" in
    https://*) ;;
    http://127.0.0.1*|http://localhost*|http://\[::1\]*) echo "note: plaintext loopback URL (development only)" ;;
    *) echo "the gateway URL must be https:// (plaintext is accepted on loopback only)" >&2; exit 64 ;;
esac
case "$runs" in ''|*[!0-9]*) echo "--runs must be a number" >&2; exit 64 ;; esac
command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 64; }
if [ -n "$cert" ] && [ -z "$cert_key" ]; then echo "--cert needs --cert-key" >&2; exit 64; fi

tmp="$(mktemp -d)" || exit 70
trap 'rm -rf "$tmp"' EXIT
umask 077

key=""
if [ -n "$key_file" ]; then
    key="$(tr -d ' \r\n' < "$key_file")" || { echo "cannot read $key_file" >&2; exit 66; }
elif [ -n "${OPCA_API_KEY:-}" ]; then
    key="$(printf '%s' "$OPCA_API_KEY" | tr -d ' \r\n')"
fi
if [ -n "$key" ]; then printf 'Authorization: Bearer %s\n' "$key" > "$tmp/auth"; else : > "$tmp/auth"; fi
if [ -z "$key" ] && [ -z "$cert" ]; then echo "no credentials: set OPCA_API_KEY, --key-file or --cert" >&2; exit 64; fi

failures=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; failures=$((failures + 1)); }
info() { printf 'info  %s\n' "$*"; }

# (Empty arrays are expanded with ${a[@]+"${a[@]}"}: macOS ships bash 3.2, where "${a[@]}" trips set -u.)
tls_args=()
[ -n "$ca" ] && tls_args+=(--cacert "$ca")
cert_args=()
[ -n "$cert" ] && cert_args+=(--cert "$cert" --key "$cert_key")

# request METHOD PATH BODY [credentials: all | cert | none] -> sets code and total; the answer is in $tmp/out
request() {
    local method="$1" path="$2" body="$3" creds="${4:-all}" out
    local args=(-sS -o "$tmp/out" -w '%{http_code} %{time_total}' --max-time 60 -X "$method"
                --noproxy '*' ${tls_args[@]+"${tls_args[@]}"})
    [ "$creds" != none ] && args+=(${cert_args[@]+"${cert_args[@]}"})
    [ "$creds" = all ] && args+=(-H "@$tmp/auth")
    if [ -n "$body" ]; then
        printf '%s' "$body" > "$tmp/body"
        args+=(-H 'Content-Type: application/json' --data-binary "@$tmp/body")
    fi
    out="$(curl "${args[@]}" "$url$path" 2> "$tmp/err")" || {
        code=0 total=0
        return 1
    }
    read -r code total <<< "$out"
    return 0
}
ms() { awk -v s="$1" 'BEGIN { printf "%d", s * 1000 + 0.5 }'; }

echo "OPCA workstation check against $url"

# 1. TLS and the gateway's health (no key needed; the client certificate, if any, is part of the handshake).
if request GET /health "" cert; then
    if [ "$code" = 200 ]; then pass "TLS handshake and /health ($(tr -d '\n' < "$tmp/out" | cut -c1-120))"
    else fail "/health answered $code: $(tr -d '\n' < "$tmp/out" | cut -c1-200)"; fi
else
    fail "cannot reach $url: $(tr -d '\n' < "$tmp/err")"
    echo "      check the URL, that the name matches the certificate, and --ca (or the CA in the OS trust store)"
    exit "$failures"
fi

# 2. Unauthenticated requests are refused.
if request GET /v1/models "" none; then
    if [ "$code" = 401 ] || [ "$code" = 403 ]; then pass "unauthenticated request refused ($code)"
    else fail "unauthenticated request answered $code (expected 401)"; fi
else
    pass "unauthenticated request refused at the TLS handshake (client certificate required)"
fi

# 3. Credentials and the model list.
if request GET /v1/models ""; then
    if [ "$code" = 200 ]; then
        ids="$(grep -o '"id":"[^"]*"' "$tmp/out" | cut -d'"' -f4 | tr '\n' ' ')"
        pass "credentials accepted; models: ${ids:-none}"
    else fail "/v1/models answered $code: $(tr -d '\n' < "$tmp/out" | cut -c1-200)"; fi
else
    fail "/v1/models: $(tr -d '\n' < "$tmp/err")"
fi

# 4. llama.vscode: POST /infill (the extension's request shape, warm-up then completion).
warm='{"id_slot":0,"input_prefix":"","input_suffix":"","input_extra":[{"text":"def area(r):\n    return 3.14159 * r * r\n","time":0,"filename":"geo.py"}],"prompt":"","n_predict":0,"samplers":[],"cache_prompt":true,"t_max_prompt_ms":500,"t_max_predict_ms":1}'
infill='{"id_slot":0,"input_prefix":"import geo\n\ndef circle_report(r):\n    ","input_suffix":"\n","input_extra":[{"text":"def area(r):\n    return 3.14159 * r * r\n","time":0,"filename":"geo.py"}],"prompt":"a = ","n_predict":32,"top_k":40,"top_p":0.99,"stream":false,"samplers":["top_k","top_p","infill"],"cache_prompt":true,"t_max_prompt_ms":500,"t_max_predict_ms":500}'
request POST /infill "$warm" >/dev/null
if request POST /infill "$infill" && [ "$code" = 200 ] && grep -q '"content"' "$tmp/out"; then
    pass "llama.vscode inline completion (/infill) in $(ms "$total") ms"
else
    fail "llama.vscode inline completion (/infill): ${code:-no answer} $(tr -d '\n' < "$tmp/out" 2>/dev/null | cut -c1-200)"
fi

# 5. Continue autocomplete (provider llama.cpp): POST /completion with the Qwen FIM template.
cont='{"prompt":"<|fim_prefix|>import geo\n\ndef circle_report(r):\n    a = <|fim_suffix|>\n<|fim_middle|>","stream":false,"n_predict":32,"temperature":0.01,"stop":["<|endoftext|>","<|fim_prefix|>","<|fim_middle|>","<|fim_suffix|>","<|fim_pad|>","<|repo_name|>","<|file_sep|>","<|im_start|>","<|im_end|>"]}'
if request POST /completion "$cont" && [ "$code" = 200 ] && grep -q '"content"' "$tmp/out"; then
    pass "Continue autocomplete (/completion) in $(ms "$total") ms"
else
    fail "Continue autocomplete (/completion): ${code:-no answer} $(tr -d '\n' < "$tmp/out" 2>/dev/null | cut -c1-200)"
fi

# 6. Inline-completion latency as the developer feels it (time to the whole answer, 32 tokens at most).
if [ "$runs" -gt 0 ]; then
    times=()
    for i in $(seq 1 "$runs"); do
        body="${infill/a = /a$i = }"
        if request POST /infill "$body" && [ "$code" = 200 ]; then times+=("$(ms "$total")"); fi
    done
    if [ "${#times[@]}" -eq "$runs" ]; then
        sorted="$(printf '%s\n' "${times[@]}" | sort -n | tr '\n' ' ')"
        p50="$(printf '%s\n' "${times[@]}" | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')"
        worst="$(printf '%s\n' "${times[@]}" | sort -n | tail -1)"
        if [ "$worst" -le 500 ]; then pass "inline completion x$runs: p50 ${p50} ms, worst ${worst} ms (target < 500 ms) [$sorted]"
        else info "inline completion x$runs: p50 ${p50} ms, worst ${worst} ms — above the 500 ms target [$sorted]"; fi
    else
        fail "inline completion: only ${#times[@]} of $runs requests succeeded"
    fi
fi

# 7. Chat (Continue provider openai, apiBase <url>/v1).
if [ "$chat" = 1 ]; then
    chatbody='{"model":"qwen2.5-coder-7b-instruct","messages":[{"role":"user","content":"Reply with the word ok."}],"max_tokens":8,"stream":false}'
    if request POST /v1/chat/completions "$chatbody" && [ "$code" = 200 ] && grep -q '"choices"' "$tmp/out"; then
        pass "chat (/v1/chat/completions) in $(ms "$total") ms"
    else
        fail "chat (/v1/chat/completions): ${code:-no answer} $(tr -d '\n' < "$tmp/out" 2>/dev/null | cut -c1-200)"
    fi
fi

# 8. Repository context (optional service).
if request GET /v1/context/status ""; then
    case "$code" in
        200) info "repository context engine: available" ;;
        *) info "repository context engine: not available ($code) — completions work without it" ;;
    esac
fi

echo
if [ "$failures" -eq 0 ]; then echo "ready: point the IDE at $url"; else echo "$failures check(s) failed"; fi
exit "$failures"
