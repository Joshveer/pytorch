Metal reshape regression · Apple M2 · FP32 · local compiler candidate

For x.amax(-1).reshape(y.shape) + y, the team compiler fused two kernels into one, yet each reduction thread still computed the same output address using symbolic division and modulo. The generated output buffer strides depended on quotients of source dimensions. Inspect team-large.txt around the output pointer and empty_strided. With a contiguous input, a known valid reshape, and every input and output dimension proved larger than one, the candidate uses target-based contiguous strides. The generated store becomes out_ptr1[x0]. See expand-large.txt. Both variants produce one kernel.

Selected candidate: expand.patch. This changes the generic torch/_refs/__init__.py reshape helper for 2-D to higher-rank symbolic targets. It is a local candidate. See ../reshape-summary.csv for additional CUDA measurements. Broad regression coverage is still pending. No other compiler change is needed on b5a0aeeb. The source for the modified helper has the same SHA-1 in the runtime and Git checkout. Native PyTorch was 2.16.0.dev20261115 (7cf0bf7e) with the team Python compiler files, as in the main Metal study. The project base uses c7963399 versions of the changed modules, loaded via the same compiler.zip as the main report.

Dynamic reshape results. Times are median queued microseconds per call. Speedups are medians of per-block paired ratios, so they can differ from ratios of the displayed medians.

Case         Input -> target                     Base     Team    Candidate   Team/cand  Base/cand
control      40x84x256 -> 5x8x84                  88.47   349.11      83.10      4.24x     1.07x
large        40x84x256 -> 5x8x12x7                96.96   997.97      82.31     12.14x     1.17x
rank5        40x84x256 -> 5x8x3x4x7               97.62  1001.22      83.37     12.05x     1.17x
small        8x15x32 -> 2x3x4x5                   33.83    33.64      25.78      1.31x     1.32x
cross        42x120x128 -> 5x7x12x12              78.77   565.62      69.40      8.12x     1.12x
reverse      5x8x12x7x256 -> 40x84              104.38    98.84     100.61      1.00x     1.01x

The five expanding cases generated 2 / 1 / 1 Metal kernels for base / team / candidate. The reverse case generated one for every revision. Each case used 12 order-balanced blocks, each with four warmups and 32 calls timed between synchronizations. The first compilation and validation were excluded. The large team's paired ratio against the candidate had an interquartile range of 12.05–12.21. The reverse control had a range of 0.98–1.00. Results are microbenchmarks and have varied in magnitude between runs.

Ablation. Limiting output writes to a single lane alone gave 3.11x on the large case and 0.86x on small. The rank-4-only stride fix alone gave 7.62x and 1.25x in that four-way run. Both changes together gave 7.44x and 1.23x. These are separate 16-block measurements in ablation-*.json. They motivated the stride-only candidate, generalized after the same cost appeared in the 3-D control. No change to lane selection is in expand.patch.

Checks. All 18 eager-vs-compiled forward and gradient comparisons passed for amax, sum and mean across six shape calls per operator, with absolute and relative tolerance 0.0002. Each operator produced four graphs over those calls, including rank changes. Six reshape-only cases preserved output values, strides, storage offsets and aliasing, covering a nonzero offset, transpose/copy, singleton, empty, channels-last, and stride-two input. See expand-checks.json.

Reproduce from this directory on a Metal-capable Mac using the b5a0aeeb team Python environment at the documented nightly and the parent compiler.zip. Scripts overlay files per process and use a scratch cache under this directory. Individual candidate patches are alternatives, not a stack.
  ../../../work/team-b5a0aeeb/bin/python compare.py ablation team,lane,stride,both large small
  ../../../work/team-b5a0aeeb/bin/python compare.py repeat base,team,stride large small cross reverse control
  ../../../work/team-b5a0aeeb/bin/python compare.py expand base,team,expand control large rank5 small cross reverse
  ../../../work/team-b5a0aeeb/bin/python checks.py expand
