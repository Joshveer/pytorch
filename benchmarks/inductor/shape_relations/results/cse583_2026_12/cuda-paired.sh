#!/bin/bash -l
set -eo pipefail
module load gcc/13.2.0 python/3.12.1 cuda/12.8.2 cudnn/12.8-v9.10.2 cmake/4.0.3 binutils/2.45
export TORCHINDUCTOR_COMPILE_THREADS=2
../venv/bin/python paired.py cuda > paired-cuda.jsonl
