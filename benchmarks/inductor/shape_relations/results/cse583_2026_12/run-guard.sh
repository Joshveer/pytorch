#!/bin/bash
set -eu
mkdir -p guards
for order in first second; do
    for cache in on off; do
        export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
        export TRITON_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR/triton"
        TORCH_LOGS=fusion,recompiles "$2" guard_order.py "$1" "$order" "$cache" > "guards/$1-$order-$cache.jsonl" 2> "guards/$1-$order-$cache.log"
    done
done
