#!/usr/bin/env bash
# Fetches the pinned third-party sources into third_party/ so the build needs no network.
# Run on a connected machine, then copy the repository (with third_party/) to the build host.
#
#   scripts/vendor_deps.sh            # all dependencies, including googletest
#   scripts/vendor_deps.sh --verify   # only check that third_party/ matches the pins
#
# The pins (name, repository, tag, commit) are read from cmake/Dependencies.cmake, so there is one
# source of truth. A tag that now resolves to a different commit is an error, not a warning.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
dest="$root/third_party"
verify_only=0
[[ "${1:-}" == "--verify" ]] && verify_only=1

mapfile -t pins < <(sed -nE 's/^ *opca_declare\(([a-z_]+) +([^ ]+) +([^ )]+).*# *([0-9a-f]{40}).*/\1 \2 \3 \4/p' \
    "$root/cmake/Dependencies.cmake")
if [[ ${#pins[@]} -eq 0 ]]; then
    echo "error: no pins found in cmake/Dependencies.cmake" >&2
    exit 1
fi

mkdir -p "$dest"
status=0
for pin in "${pins[@]}"; do
    read -r name repo tag commit <<<"$pin"
    dir="$dest/$name"
    if [[ ! -d "$dir/.git" ]]; then
        if [[ $verify_only -eq 1 ]]; then
            echo "missing  $name"
            status=1
            continue
        fi
        rm -rf "$dir"
        echo "fetch    $name $tag"
        git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$tag" "$repo" "$dir"
    fi
    actual=$(git -C "$dir" rev-parse HEAD)
    if [[ "$actual" != "$commit" ]]; then
        echo "MISMATCH $name: $tag is $actual, pinned $commit" >&2
        status=1
    else
        echo "ok       $name $tag $commit"
    fi
done
exit $status
