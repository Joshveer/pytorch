#!/bin/bash
set -eu
mkdir -p models
for round in 1 2; do
    revisions="c7963399 b5a0aeeb"
    if [[ "$round" == 2 ]]; then revisions="b5a0aeeb c7963399"; fi
    for rev in $revisions; do
        dest="models/$1-$rev-$round"
        export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
        export TRITON_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR/triton"
        "$2" -u model_bench.py "$1" "$rev" "$round" > "$dest.jsonl" 2> "$dest.log"
    done
done
