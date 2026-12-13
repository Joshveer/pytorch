Official PyTorch nightly on Apple M2 · December 11, 2026

Finding. A second valid reshape produced incorrect values on the unmodified December 10 nightly. With gradients enabled, the function x.amax(-1).reshape(y.shape) + y returned 44 of 120 values outside eager tolerance. A standalone program using torch.compile(fullgraph=True) reproduced it with a fresh Inductor cache. Running just the small shape in a fresh process passed. The course compiler b5a0aeeb over the older November 15 binary reproduced the same 44 incorrect elements. These are distinct from the independent-shape inference timings below.

Runtime. 2.17.0.dev20261210, 6cde747d96b3423596104a501758e98906c2521b, Python 3.13 arm64. Eight key files including the native library, extension, _refs and Inductor modules matched the wheel's RECORD. See verified-wheel-hashes.json and the two *-version.json files. This was the newest installed official build found in the project; no newer wheel was present in the workspace at the time of this test. All modifications were isolated to candidate processes. The standalone reproduction has no custom backend, loader, or team code.

Reproduction from project root:
  TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" work/upstream-dec10/bin/python outputs/project-eval/reshape-investigation/upstream-dec10/repro.py

Observed Terminal output (abbreviated):
  2.17.0.dev20261210 6cde747d96b3423596104a501758e98906c2521b
  (5, 8, 12, 7) actual/eager strides (672, 84, 7, 1) (672, 84, 7, 1) wrong elements 0
  (2, 3, 4, 5) actual/eager strides (48, 12, 3, 1) (60, 20, 5, 1) wrong elements 44
  AssertionError: The values for attribute 'stride()' do not match: (48, 12, 3, 1) != (60, 20, 5, 1).

Diagnosis. The original first call reduces (40,84,256) to (40,84) then reshapes to (5,8,12,7). Its generated output stride 84 // 12 = 7 works. The second reduces (8,15,32) to (8,15) and reshapes to (2,3,4,5). Both factorizations have 120 values, but 15 // 4 = 3 gives a stride of 3 where 5 is needed. This overlaps adjacent rows, e.g. offsets for [0,0,0,3] and [0,0,1,0] both become 3. In nightly-trainTrue-stream.txt lines 108 and 372 the same allocation expression is emitted twice, including s27 // s48. Both captured forwards have the same AOT ID despite two Dynamo graphs. Follow-up testing isolated the combined guard precedence error. See diagnostic.txt and guard-*-stock.txt.

In stream.py the pristine nightly failed on amax and sum with requires_grad=True, with 44 incorrect values each. Training-enabled mean and all inference cases passed. This script stops each stream on its first failure. The candidate in expand.patch derives contiguous strides from target dimensions and passed all 24 calls (three reductions × two gradient modes × four shapes). It passed six extra layout/alias checks and 18 forward and gradient checks in checks.py. The pristine checks.py nightly run stopped on the same stride discrepancy. The results are in *-stream.json and expand-checks.json. The candidate is a local workaround and optimization, and a more general fix for cache guards may be required.

Timing. Two isolated processes, same official native nightly and compiler files except _refs in candidate. Inference only, separately compiled shapes, 20 balanced pairs per case in each run. Four warmup calls and 32 queued calls per block, synchronized around timing. Second run reversed case order and worker order with a fresh cache. Ratios are median nightly/candidate over paired blocks. All measured outputs passed eager value and stride checks.

Case          Nightly µs   Candidate µs   Run 1 ratio   Run 2 ratio   Kernels unchanged
3-D control      123.28        128.10         1.039x        1.056x       2
4-D large         92.73         79.65         1.163x        1.139x       2
5-D large         91.46         79.79         1.144x        1.149x       2
4-D small         26.34         23.43         1.135x        1.192x       2
4-D cross         73.02         64.97         1.125x        1.141x       2
4-D to 2-D        81.30         80.91         1.003x        1.021x       1

The two time columns are separate medians from run 1. The ratio of separate medians can differ from the median paired ratio, particularly for the 3-D control. All inputs use FP32. See official-*.json and repeat-*.json for raw blocks and quartiles. The nightly still emits two kernels for the rank-expanding cases, and the candidate simplifies the second kernel's output address to a flat index. The earlier 12.14x speedup belongs only to the regressed course branch. The official rank-4 large case improved by 1.14–1.16x here.

Additional commands from this directory, using the official nightly interpreter and a different RESHAPE_SCRATCH directory per run:
  python compare.py official nightly,expand control large rank5 small cross reverse
  python compare.py repeat expand,nightly reverse cross small rank5 large control
  python stream.py nightly
  python stream.py expand
  python checks.py expand
