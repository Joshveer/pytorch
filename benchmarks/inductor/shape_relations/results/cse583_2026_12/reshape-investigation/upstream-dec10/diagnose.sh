#!/bin/bash
set -eu
export OMP_PREFIX=/opt/homebrew/opt/libomp
for device in mps cpu; do
    for mode in stock fix; do
        export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
        "$1" guard_diagnostic.py "$device" add yes "$mode" > "guard-$device-$mode.txt"
    done
done
