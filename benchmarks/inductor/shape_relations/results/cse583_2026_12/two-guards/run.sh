#!/bin/bash
set -eu
for trial in 1 2; do
    for order in first second unequal; do
        variants="off team joint"
        if [[ "$trial" == 2 ]]; then variants="joint team off"; fi
        for mode in $variants; do
            export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
            dest="$1-$order-$mode-$trial"
            TORCH_LOGS=fusion,recompiles "$2" -u experiment.py "$1" "$mode" "$order" "$trial" > "$dest.jsonl" 2> "$dest.log"
        done
    done
done
