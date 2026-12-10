#!/usr/bin/env bash
# Checks a running deploy/compose.yaml stack: container hardening, zero egress from every container
# and network, and (with --user) the gateway end to end as a developer would use it.
#
#   deploy/verify.sh [--user alice] [--url https://opca.internal:8443]
#
# Egress probes connect to public addresses that answer on the open internet (1.1.1.1, 8.8.8.8,
# 9.9.9.9; port 443 and 53) and resolve public names: every attempt must fail. Run it with the host
# online — that is the point: the stack must not reach out even when the host could.
# Exit status: the number of failed checks.
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
user="" url=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --user) user=$2; shift 2 ;;
        --url) url=$2; shift 2 ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
failures=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; failures=$((failures + 1)); }
info() { printf 'info  %s\n' "$*"; }

project=opca
mapfile -t containers < <(docker ps --filter "label=com.docker.compose.project=$project" --format '{{.Names}}' | sort)
[[ ${#containers[@]} -gt 0 ]] || { echo "no running containers of compose project '$project'" >&2; exit 1; }

echo "== hardening"
for c in "${containers[@]}"; do
    svc=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.service"}}' "$c")
    u=$(docker inspect -f '{{.Config.User}}' "$c")
    ro=$(docker inspect -f '{{.HostConfig.ReadonlyRootfs}}' "$c")
    caps=$(docker inspect -f '{{json .HostConfig.CapDrop}}' "$c")
    nnp=$(docker inspect -f '{{json .HostConfig.SecurityOpt}}' "$c")
    priv=$(docker inspect -f '{{.HostConfig.Privileged}}' "$c")
    ok=1
    [[ -n "$u" && "$u" != "0" && "$u" != root && "$u" != "0:0" ]] || ok=0
    [[ "$ro" == true && "$caps" == *ALL* && "$nnp" == *no-new-privileges* && "$priv" == false ]] || ok=0
    if [[ $ok -eq 1 ]]; then pass "$svc: user $u, read-only root, no capabilities, no-new-privileges"
    else fail "$svc: user='$u' read_only=$ro cap_drop=$caps security_opt=$nnp privileged=$priv"; fi
    rw=$(docker inspect -f '{{range .Mounts}}{{if and .RW (or (eq .Destination "/models") (eq .Destination "/etc/opca/keys") (eq .Destination "/srv/opca/mirrors"))}}{{.Destination}} {{end}}{{end}}' "$c")
    [[ -z "$rw" ]] || fail "$svc: writable mounts that must be read-only: $rw"
    published=$(docker inspect -f '{{range $p, $b := .NetworkSettings.Ports}}{{if $b}}{{$p}} {{end}}{{end}}' "$c")
    case "$svc" in
        gateway|grafana) ;;
        *) [[ -z "$published" ]] || fail "$svc publishes ports: $published" ;;
    esac
done

# A shell that exists in the image: bash (OPCA, CUDA images) or sh (Prometheus, Grafana).
probe_in() {  # <container> -> 0 if any outbound attempt succeeded
    local c=$1
    if docker exec "$c" bash -c 'true' 2>/dev/null; then
        docker exec "$c" bash -c '
            for t in 1.1.1.1/443 8.8.8.8/53 9.9.9.9/443; do
                timeout 5 bash -c "exec 3<>/dev/tcp/$t" 2>/dev/null && { echo "reached $t"; exit 0; }
            done
            for n in example.com archive.ubuntu.com; do
                timeout 5 getent hosts "$n" >/dev/null 2>&1 && { echo "resolved $n"; exit 0; }
            done
            exit 1'
    else
        docker exec "$c" sh -c '
            for u in http://1.1.1.1/ https://9.9.9.9/; do
                timeout 5 wget -q -T 4 -O /dev/null "$u" 2>/dev/null && { echo "reached $u"; exit 0; }
            done
            timeout 5 nslookup example.com >/dev/null 2>&1 && { echo "resolved example.com"; exit 0; }
            exit 1'
    fi
}

echo "== egress from each container"
for c in "${containers[@]}"; do
    svc=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.service"}}' "$c")
    if out=$(probe_in "$c" 2>&1); then fail "$svc: $out"; else pass "$svc: no outbound connection, no external DNS"; fi
done

echo "== egress from a fresh container on each network (what any process there would get)"
image=$(docker inspect -f '{{.Config.Image}}' "$(docker ps -q --filter "label=com.docker.compose.service=context" | head -n1)" 2>/dev/null || true)
[[ -n "$image" ]] || image=opca/services:latest
for net in opca-internal opca-edge; do
    if out=$(docker run --rm --network "$net" --dns 127.0.0.1 --entrypoint bash "$image" -c '
            for t in 1.1.1.1/443 8.8.8.8/53; do timeout 5 bash -c "exec 3<>/dev/tcp/$t" 2>/dev/null && { echo "reached $t"; exit 0; }; done
            exit 1' 2>&1); then
        fail "$net: $out"
    else
        pass "$net: no route out"
    fi
done

echo "== services"
for c in "${containers[@]}"; do
    svc=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.service"}}' "$c")
    h=$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}running{{end}}' "$c")
    case "$h" in healthy|running) pass "$svc: $h" ;; *) fail "$svc: $h" ;; esac
done

if [[ -n "$user" ]]; then
    echo "== gateway end to end as $user"
    d="$here/state/users/$user"
    [[ -n "$url" ]] || url="https://127.0.0.1:${OPCA_GATEWAY_PORT:-8443}"
    if "$root/ide/check/opca-check.sh" --url "$url" --ca "$d/ca.pem" --key-file "$d/key" --cert "$d/$user.pem" \
            --cert-key "$d/$user-key.pem" --runs 3; then
        pass "gateway: the IDE requests work for $user"
    else
        fail "gateway: ide/check/opca-check.sh failed for $user"
    fi
else
    info "add --user <name> to check the gateway end to end"
fi

echo
[[ $failures -eq 0 ]] && echo "all checks passed" || echo "$failures check(s) failed"
exit "$failures"
