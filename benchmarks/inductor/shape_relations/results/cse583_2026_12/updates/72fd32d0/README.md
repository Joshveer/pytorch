# Contiguous reshape follow-up on Apple M2

Commit `72fd32d0` changes the stride calculation in `torch/_refs/__init__.py`.
The earlier study remains pinned to its measured revisions. For this check
all 12 changed Python modules matched the checkout, with the same PyTorch
November 15 native runtime (7cf0bf7e) across arms.

The FP32 workload was `x.amax(-1).reshape(y.shape) + y`. Values are median
warm microseconds per call across 12 order-balanced blocks of 32 calls.
Speedup is the median of paired baseline / patched times.

| Case | Base c7963399 | Before 1ddbca26 | Fixed 72fd32d0 | Base / fixed |
|---|---:|---:|---:|---:|
| small | 34.06 | 34.77 | 26.48 | 1.286× |
| large | 98.64 | 999.75 | 85.19 | 1.149× |
| cross | 76.71 | 562.34 | 68.29 | 1.123× |
| control | 98.27 | 393.90 | 87.23 | 1.130× |
| rank5 | 98.31 | 999.50 | 84.83 | 1.170× |
| reverse | 82.49 | 82.93 | 82.81 | 1.002× |

The three arms used separate processes. The base and pre-fix workers used
the same sources as the previous Metal study. The patched worker loaded the
committed helper directly. The shape definitions and timing loop are in
[compare.py](../7d193ca6/reshape/compare.py). The corresponding direct
dispatch [replay](../7d193ca6/reshape/replay-flat.json) holds buffers fixed
and tests indexing and lane changes on the original generated kernels.

The new Dynamo test produced two graphs before and one after. The four
suites ran 801 tests with 589 passes and 212 skips (40 recompilation,
599 shape relation, 122 general fusion and 40 symbolic batching tests).
All 18 additional forward/gradient comparisons and six layout and alias
checks passed. This revision was tested locally on the M2. The earlier
A40 timings cover the experimental version of the stride rule.
