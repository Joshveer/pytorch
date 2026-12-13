#!/bin/bash
set -eu
mkdir -p streams
for spec in on off; do
  for order in first second; do
    export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
    export TRITON_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR/triton"
    TORCH_LOGS=fusion,recompiles "$2" stream.py "$1" "$order" "$spec" > "streams/$1-$order-$spec.json" 2> "streams/$1-$order-$spec.log"
  done
done
