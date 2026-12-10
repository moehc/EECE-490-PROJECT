#!/usr/bin/env bash
# Host firewall for deploy/compose.yaml: containers on the OPCA networks may answer connections and talk
# to each other, and nothing else. Run as root after `docker compose up` created the bridges, and at
# every boot (docs/m8-deploy.md has a systemd unit). Idempotent.
#
#   sudo deploy/egress-firewall.sh            # install or refresh
#   sudo deploy/egress-firewall.sh --remove   # take the rules out
#
# Rules (iptables; Docker's DOCKER-USER chain is evaluated before Docker's own forwarding rules):
#   FORWARD from opca-int / opca-edge: replies (ESTABLISHED,RELATED) and traffic to the two OPCA
#     subnets pass; everything else is logged (rate-limited) and dropped.
#   INPUT from the bridges: new connections to the host itself (sshd, the Docker API, a local DNS
#     resolver, ...) are dropped.
#   IPv6: the networks have none; forwarded IPv6 from the bridges is dropped anyway.
set -euo pipefail

INT_SUBNET=172.30.0.0/24
EDGE_SUBNET=172.31.0.0/24
BRIDGES=(opca-int opca-edge)
CHAIN=OPCA-EGRESS

[[ $(id -u) -eq 0 ]] || { echo "run as root" >&2; exit 1; }
command -v iptables >/dev/null || { echo "iptables is required" >&2; exit 1; }

remove() {
    for br in "${BRIDGES[@]}"; do
        while iptables -D DOCKER-USER -i "$br" -j "$CHAIN" 2>/dev/null; do :; done
        while iptables -D INPUT -i "$br" -m conntrack --ctstate NEW -j DROP 2>/dev/null; do :; done
        if command -v ip6tables >/dev/null; then
            while ip6tables -D FORWARD -i "$br" -j DROP 2>/dev/null; do :; done
        fi
    done
    iptables -F "$CHAIN" 2>/dev/null || true
    iptables -X "$CHAIN" 2>/dev/null || true
}

if [[ ${1:-} == --remove ]]; then
    remove
    echo "OPCA egress rules removed"
    exit 0
fi

iptables -nL DOCKER-USER >/dev/null 2>&1 || { echo "no DOCKER-USER chain: is Docker running with its iptables integration?" >&2; exit 1; }
for br in "${BRIDGES[@]}"; do
    [[ -e "/sys/class/net/$br" ]] || echo "note: bridge $br does not exist yet (start the stack first); rules are installed anyway" >&2
done

iptables -N "$CHAIN" 2>/dev/null || iptables -F "$CHAIN"
iptables -A "$CHAIN" -m conntrack --ctstate ESTABLISHED,RELATED -j RETURN
iptables -A "$CHAIN" -d "$INT_SUBNET" -j RETURN
iptables -A "$CHAIN" -d "$EDGE_SUBNET" -j RETURN
iptables -A "$CHAIN" -m limit --limit 6/min --limit-burst 10 -j LOG --log-prefix "opca-egress-drop: "
iptables -A "$CHAIN" -j DROP
for br in "${BRIDGES[@]}"; do
    iptables -C DOCKER-USER -i "$br" -j "$CHAIN" 2>/dev/null || iptables -I DOCKER-USER 1 -i "$br" -j "$CHAIN"
    iptables -C INPUT -i "$br" -m conntrack --ctstate NEW -j DROP 2>/dev/null || iptables -I INPUT 1 -i "$br" -m conntrack --ctstate NEW -j DROP
    if command -v ip6tables >/dev/null; then
        ip6tables -C FORWARD -i "$br" -j DROP 2>/dev/null || ip6tables -I FORWARD 1 -i "$br" -j DROP
    fi
done
echo "OPCA egress rules installed:"
iptables -S "$CHAIN"
iptables -S DOCKER-USER | grep -- "$CHAIN"
