#!/bin/bash -l
set -eo pipefail
module load gcc/13.2.0 python/3.12.1 cuda/12.8.2 cudnn/12.8-v9.10.2 cmake/4.0.3 binutils/2.45
export TORCHINDUCTOR_COMPILE_THREADS=2
source ../../venv/bin/activate
patch -o candidate_refs.py ../../pytorch/torch/_refs/__init__.py < expand.patch
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
python checks.py expand
for pair in team-1 expand-1 expand-2 team-2; do
    export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
    python time_views.py "${pair%-*}" > "$pair.jsonl"
done
