# CSE 583 results · December 2026

The primary experiment compares the Inductor Python sources at `c7963399` and `b5a0aeeb`, with each device's native runtime held fixed. We measured 23 workloads in static and dynamic modes, with two revisions and two run orders on Apple M2, NVIDIA A40, and RTX PRO 6000 Blackwell. The 552 records include BF16 gradient mismatches. We exclude failing comparisons from speedups.

**Start with [the three-device data](all-gpus.csv), [the course summary](course-notes.txt), and [the local HTML report](results.html).** Open the HTML in a local checkout to use its links. The preferred M2 estimates use [alternating blocks](balanced-metal.csv). CUDA results use two process orders. A ratio above 1 means faster execution on the same GPU.

![Dynamic-shape speedups](figures/workloads.png)

## What changed the result?

For a fixed input of 2 × 512 × 512 on M2, varying only sequence length left both compilers at one generated kernel. Varying hidden width reduced two kernels to one. Across the three split-head operations, width-only speedups ranged from 5.82× to 7.56×. The fixed-width decoder measurements on M2 and A40 were close to parity.

![Axis control](figures/dynamic-dimensions.png)

## Contiguous reshape fix

[Follow-up measurements for 72fd32d0](updates/72fd32d0/README.md) show the
large dynamic M2 reshape at 85.19 µs after the fix, versus 98.64 µs on the
project baseline and 999.75 µs before the fix.

## Evidence map

- [M2 suite rerun](updates/7d193ca6/summary.csv) compares the project base with `7d193ca6` on 42 passing workload/mode combinations. Generated kernel definitions and launch sites are counted separately. [Direct comparison](updates/7d193ca6/tip-compare.jsonl) and [layout checks](updates/7d193ca6/layout.jsonl) cover the update from `b5a0aeeb`.
- [A40 repeat](repeatA40/summary.csv) and [Blackwell main study](blackwell/summary.csv). The large softmax workload ran first in the A40 repeat. The main run compiled smaller sizes first. Blackwell XSA varied across the two orders.
- [Decoder inference](models/summary.csv), [BF16 checks](bf16/summary.csv), [first-call costs](costs/costs.csv), [shape transitions](costs/transitions.csv), and [guard selection](guards.html). The four supplemental Blackwell runs were still pending at the last successful scheduler check.
- [Reshape measurements](reshape-summary.csv), [Metal ablation](reshape-investigation/README.txt), [guard experiments](two-guards/measurements.csv), [split and concatenate correctness](inverse-check/README.txt), and [guard precedence](guard-fix/verification.txt) include local experiments. Prototype timings are separate from main-branch results.
- [Earlier measurements](earlier/), [initial guard timing runs](size-swap/), and [GPU preflight](preflight/) are historical controls. Compiler revisions and timing procedures vary. The earlier rank-four patches are alternatives.
- [Method and reproduction instructions](method.txt). To reconstruct the compiler archives from the Git objects in a full checkout, run `python3 build_archives.py` from this directory. Run the workload scripts in a scratch copy to preserve the recorded outputs. Machine-specific paths in logs have been shortened.
