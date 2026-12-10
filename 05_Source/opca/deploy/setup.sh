#!/usr/bin/env bash
# One-time setup of deploy/state/ for deploy/compose.yaml: private CA and the gateway's TLS
# certificate, the keys services use to talk to each other, developer credentials, live copies of the
# configuration, file ownership for the container users. Rerunning keeps what exists and adds what is
# missing (new --user entries, new configs); it never rotates a key or certificate by itself.
#
#   sudo deploy/setup.sh --san DNS:opca.internal [--san IP:10.0.0.5] [--user alice ...] [--cpu]
#                        [--models DIR] [--bin DIR]
#
#   --san     names developers use to reach the gateway (must match the URL in their IDE)
#   --user    a developer: API key + client certificate in deploy/state/users/<name>/ (hand over that
#             folder; it is the only copy of the key)
#   --cpu     opca-inferd without a GPU (deploy/config/inferd.cpu.toml; use with compose.cpu.yaml)
#   --models  the model directory (default ../models); its models.lock pins the weights' SHA-256
#   --bin     directory with opca-ca and opca-keys (default: a build tree, else the opca/services image)
#
# Run as root so the files can be given to the container users (uid 10001 for OPCA, 472 for Grafana);
# otherwise the script prints the chown commands to run.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
state="$here/state"
models="$root/models"
bin=""
cpu=0
sans=()
users=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --san) sans+=(--san "$2"); shift 2 ;;
        --user) users+=("$2"); shift 2 ;;
        --cpu) cpu=1; shift ;;
        --models) models=$2; shift 2 ;;
        --bin) bin=$2; shift 2 ;;
        -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

# Tools: a local build, or the services image (which carries opca-ca and opca-keys).
if [[ -z "$bin" ]]; then
    for d in "$root"/build/*/tools "$root"/build/tools; do
        if [[ -x "$d/opca-ca/opca-ca" && -x "$d/opca-keys/opca-keys" ]]; then bin="$d"; break; fi
    done
fi
if [[ -n "$bin" && -x "$bin/opca-ca/opca-ca" ]]; then
    opca_ca() { "$bin/opca-ca/opca-ca" "$@"; }
    opca_keys() { "$bin/opca-keys/opca-keys" "$@"; }
elif [[ -n "$bin" && -x "$bin/opca-ca" ]]; then
    opca_ca() { "$bin/opca-ca" "$@"; }
    opca_keys() { "$bin/opca-keys" "$@"; }
elif docker image inspect opca/services:latest >/dev/null 2>&1; then
    in_image() { docker run --rm -i --network none -u "$(id -u):$(id -g)" -v "$state:$state" -w "$state" --entrypoint "$1" opca/services:latest "${@:2}"; }
    opca_ca() { in_image /usr/local/bin/opca-ca "$@"; }
    opca_keys() { in_image /usr/local/bin/opca-keys "$@"; }
else
    echo "opca-ca/opca-keys not found: build the project, pass --bin, or build the services image first" >&2
    exit 2
fi

umask 077
mkdir -p "$state"/{pki,tls,keys,secrets,config,users}
cd "$state"

# ---- PKI ----
if [[ ! -s pki/ca.pem ]]; then
    opca_ca init --dir pki --cn "OPCA CA"
fi
if [[ ! -s pki/gateway.pem ]]; then
    [[ ${#sans[@]} -gt 0 ]] || { echo "first run: --san DNS:<gateway name> is required" >&2; exit 2; }
    opca_ca server --dir pki --name gateway "${sans[@]}"
fi
cp pki/ca.pem pki/gateway.pem pki/gateway-key.pem tls/

# ---- keys between services (raw key in secrets/, its digest in the receiving service's key file) ----
service_key() {  # <secret file> <key file> <client name> [--forward-scope]
    local secret="secrets/$1" keyfile="keys/$2" name=$3 extra=${4:-}
    [[ -s "$secret" ]] && return 0
    local out key
    # shellcheck disable=SC2086
    out=$(opca_keys new "$name" $extra --file "$keyfile")
    key=$(grep -o 'opca_[0-9a-f]\{64\}' <<< "$out")
    [[ -n "$key" ]] || { echo "could not create the key for $name in $keyfile" >&2; exit 1; }
    printf '%s\n' "$key" > "$secret"
}
touch keys/inferd.keys keys/context.keys keys/review.keys keys/users.keys
service_key inferd-gateway.key inferd.keys gateway --forward-scope
service_key context-inferd.key inferd.keys context
service_key review-inferd.key inferd.keys review
service_key context-gateway.key context.keys gateway --forward-scope
service_key review-gateway.key review.keys gateway --forward-scope
[[ -s secrets/grafana-admin ]] || head -c 24 /dev/urandom | base64 | tr -d '/+=' > secrets/grafana-admin

# ---- developers ----
for u in ${users[@]+"${users[@]}"}; do
    d="users/$u"
    if [[ -s "$d/key" ]]; then echo "user $u exists"; continue; fi
    mkdir -p "$d"
    out=$(opca_keys new "$u" --file keys/users.keys)
    grep -o 'opca_[0-9a-f]\{64\}' <<< "$out" > "$d/key"
    opca_ca client --dir pki --name "$u" >/dev/null
    mv "pki/$u.pem" "pki/$u-key.pem" "$d/"
    cp pki/ca.pem "$d/ca.pem"
    echo "user $u: $state/$d/ (key, $u.pem, $u-key.pem, ca.pem); see docs/m6-ide.md"
done

# ---- configuration (live copies; edit these, not the templates) ----
for f in gateway context review; do
    [[ -s "config/$f.toml" ]] || cp "$here/config/$f.toml" "config/$f.toml"
done
if [[ ! -s config/inferd.toml ]]; then
    template="$here/config/inferd.toml"
    [[ $cpu -eq 1 ]] && template="$here/config/inferd.cpu.toml"
    if [[ -s "$models/models.lock" ]]; then
        "$root/scripts/fill_checksums.sh" "$template" "$models/models.lock" > config/inferd.toml
    else
        echo "warning: $models/models.lock not found: inferd.toml has no weight digests (run scripts/prepare_models.sh)" >&2
        cp "$template" config/inferd.toml
    fi
fi

# ---- ownership: the containers run as uid 10001 (OPCA) and 472 (Grafana) ----
opca_files=(config tls/ca.pem tls/gateway.pem tls/gateway-key.pem keys secrets/inferd-gateway.key secrets/context-inferd.key
            secrets/review-inferd.key secrets/context-gateway.key secrets/review-gateway.key)
chmod 0700 pki users
chmod 0500 config keys tls secrets 2>/dev/null || true
chmod 0400 config/* keys/* secrets/* tls/*
if [[ $(id -u) -eq 0 ]]; then
    chown -R 10001:10001 "${opca_files[@]}"
    chown 10001:10001 config keys tls
    chown 472:472 secrets/grafana-admin
    chmod 0555 secrets            # each container reads only the files mounted into it
else
    echo
    echo "Not root: give the files to the container users with"
    echo "  sudo chown -R 10001:10001 $(printf '%s ' "${opca_files[@]/#/$state/}")"
    echo "  sudo chown 10001:10001 $state/config $state/keys $state/tls && sudo chown 472:472 $state/secrets/grafana-admin && sudo chmod 0555 $state/secrets"
fi
echo
echo "state ready in $state. Grafana admin password: $state/secrets/grafana-admin"
echo "next: docker compose -f deploy/compose.yaml up -d --build; sudo deploy/egress-firewall.sh; deploy/verify.sh"
