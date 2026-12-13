CPU cost of declining the split → cat optimization

A one-thread FP32 test on Apple M2 ran split([512,512], 1) followed by cat and
a last-dimension maximum on a 512 × 1024 tensor. Each process was warmed for
five calls before a 50-call block, alternating order across 20 pairs.
The first run compared the stock Dec 10 nightly with the metadata guard. On
a transpose, the guard restored a 2 MiB intermediate and raised the median
from 91.95 to 218.29 µs (2.38× runtime). Plain and nonzero-offset contiguous
cases stayed close to parity. See perf.jsonl and benchmark.py fixed.

The follow-up used a local rule ignoring stride differences when every direct
consumer was amax, amin, or sum. The rest of the metadata and output tests
remained active. On a transpose, the median moved from 87.67 to 87.99 µs
(1.002× paired ratio). See followup.jsonl and benchmark.py reduced. These
variants probe a matcher in process and leave the installation untouched.
The narrower rule is experimental. Its 36 CPU comparisons passed for values,
strides and absence of input aliasing, including transposed and offset inputs
and a mix of amax and a layout-sensitive consumer. The matrix covers amax
and sum but does not exhaustively test every reduction, dtype, or backend.

The saved 01 and 02 patches use the conservative guard. A maintainer could
choose to limit a special case to reductions after reviewing numerical
and observable layout behavior. Report both the gain and the cost.

The expanded check (expanded.py cpu reduced and expanded.py mps reduced)
passed all 45 cases per device including full sum, row minimum, both
extrema together, and a mixed layout-sensitive consumer. The tested
exception is in benchmark.py. The patch files remain the conservative
variants and exclude the experimental exception.

A third variant, functional-reductions.patch, applies on top of combined.patch.
It recognizes direct, non-mutating ATen operations with torch.Tag.reduction.
It passed seven focused tests each on M2 and CPU, including a positive test
that requires the transposed amax pattern to remain optimized. Its logs
are tagged-mps.log and tagged-cpu.log. The 45-case matrix and time ratios
above refer to the explicit four-overload version. The reduction tag
describes aggregation and is not a guarantee of layout insensitivity.
Treat the tag-based version as a design alternative requiring further review.

Follow-up on the tag-based alternative. tagged_controls.py passed all 69
checks per backend on CPU and M2, covering 23 operations in three input
layouts. Pass the device and the patched post_grad.py source path as arguments.
The transposed row maximum matched the elimination pattern, and the transposed
mixed-consumer graph kept the copy. The measurements in perf.jsonl and
followup.jsonl only time the original and explicit four-overload policies.

Retained-axis stress test. In a 4 × 4 × W tensor with the first two axes
transposed, we reduced the final dimension then read four values at absolute
offset zero. W was 1, 3, or 16 and the reduction was amax, sum, or mean.
On both MPS and CPU all nine cases returned correct values on stock, the
conservative read fix, and the reduction-tag candidate. Stock and tagged
each recorded nine pattern matches and the conservative guard recorded zero.
The tag only identifies aggregation. These results cover selected operations,
not a proof that every present and future tagged operator has this property.
