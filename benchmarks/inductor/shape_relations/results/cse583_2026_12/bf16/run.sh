#!/bin/bash
set -eu
for rev in c7963399 b5a0aeeb; do
    export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
    "$2" bf16/check.py "$1" "$rev" 1 > "bf16/$1-$rev.jsonl" 2> "bf16/$1-$rev.log"
done
