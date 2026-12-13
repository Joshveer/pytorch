#!/bin/bash
set -eu
for op in view add sine sum; do
    for grad in yes no; do
        export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
        "$1" minimize.py mps "$op" "$grad"
    done
done
