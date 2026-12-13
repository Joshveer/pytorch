#!/bin/bash
set -eu
for mode in default no-aot no-fx off; do
    for order in AB BA; do
        export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
        "$1" cache_probe.py "$2" "$mode" "$order"
    done
done
