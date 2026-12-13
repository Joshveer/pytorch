#!/bin/bash
set -eu
for round in 1 2; do
    revisions="c7963399 b5a0aeeb"
    if [[ "$round" == 2 ]]; then revisions="b5a0aeeb c7963399"; fi
    for rev in $revisions; do
        mkdir -p focus; dest="focus/$1-$rev-$round"
        export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
        export TRITON_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR/triton"
        "$2" -u repeat_focus.py "$1" "$rev" "$round" > "$dest.jsonl" 2> "$dest.log"
    done
done
