Split followed by concatenation · CPU and Apple Metal
Working note for local review, December 11, 2026

Finding

For an input slice with shape (4, 4) beginning at storage offset four, splitting
into two equal pieces and immediately joining them must produce a fresh result.
Its first four values are [4, 5, 6, 7]. Read those values at absolute offset
zero and add one. Eager returns [5, 6, 7, 8]. The compiled function returns
[1, 2, 3, 4]. The same program with a transposed input should return
[1, 5, 9, 13] and instead returns [1, 2, 3, 4]. Both are forward-only examples.
Run python repro.py from this folder with an Inductor-capable CPU installation.

A second case involves the result itself. Running python alias.py shows that
mutating the joined output can change the original input. This overlaps
existing work on preserving input/output aliasing. The first failure occurs
inside the compiled region, before any final copy could repair it.

Scope

The original official wheel is PyTorch 2.17.0.dev20261210, 6cde747d96.
The relevant post_grad.py file at baee9fdf968b24ba0c29f1c3cdd4741af43af78e
matched the wheel byte for byte. The team branch 7d193ca6 also reproduces
these failures. That commit addresses the other direction, cat then split.
The tested upstream installation was a nightly, not a complete build of main.

Evidence and candidate

01-preserve-reads.patch checks the input and cat metadata before allowing the
existing passthrough rewrite. It checks offsets when a user observes storage
placement and checks strides because a pointwise operation such as sin can
propagate layout to a subsequent as_strided. It includes two numerical tests.
02-preserve-output.patch applies after 01. It also declines the rewrite when
the cat or one of its views escapes the graph. This is conservative. Apply
combined.patch instead for the two changes together.

The new numerical tests and returned-storage test all failed on the original
compiler. The three existing split-with-sizes positive/control methods passed.
Forcing the test module's device to CPU and MPS independently, the numerical
patch passed 5/5 on each device, and the combined patch passed 6/6 on each.
The normal runner gates the file on GPU availability. The local runner imports
the tests from the pinned source and sets GPU_TYPE explicitly. CPU compilation
on this Mac used an isolated compiler wrapper that supplies the missing Darwin
uint alias. The Apple Metal tests do not require that wrapper.

The CPU probe.py matrix uses the original predicate and a process-local
variant. All 18 cases passed with the combined metadata check on each of the
official and team runtimes. In the separate MPS checks, all 24 isolated
comparisons passed with the combined change. With persistent caches the 18
split-cat checks passed, but one of six unrelated controls still failed on
a static input after changing storage offsets. The same plain as_strided
control fails on stock. It has no split or cat and needs separate diagnosis.

Limit

Keeping a cat when shape and stride metadata differ can slow a subsequent
reduction on transposed input. See performance/ for controls. The numerical
reproduction and maintainer discussion are the immediate deliverables.
These are local patches. Nothing has been submitted to PyTorch.

Stable release follow-up

Official 2.15.0 on CPU and Metal shows the same incorrect values for both
the transposed and offset examples. The CPU run supplied the Darwin uint
alias workaround described above. See ../stable/{cpu,mps}.jsonl. The
stable release also reproduced the independent guard-precedence case.
This folder's run.py is a test harness for a scratch checkout at baee9fdf.
Place it at the checkout root, add the tests under test/inductor in both
arms and apply the corresponding source changes for the fixed arm.
Run python run.py stock cpu and python run.py fixed cpu, then repeat on mps.
The stock arm should use an untouched installed wheel outside the source tree.
The local measurements used a scratch tree containing only those two source
files. Ensure the scratch tree does not shadow the wheel's torch package.

Training. Run python training_repro.py cpu and python training_repro.py mps
in fresh cache directories. On stock 2.15.0 and 2.17.0.dev20261210 the
example returns 14 instead of 126 and a first gradient row of [0, 2, 4, 6]
instead of [8, 10, 12, 14]. This reproduces with default cache settings.
For the separate training.py matrix, caches were disabled. Both CPU and
Metal failed 6/12 cases on the original nightly, including static and dynamic
shapes. The numerical guard in 01-preserve-reads.patch passed 12/12 cases
on each, checking the scalar result and every input gradient. Run training.py
with device and either stock or a path to the patched post_grad.py.

Spellings control. On the December 10 nightly M2, both static and dynamic
compilation failed for explicit split sizes [2, 2] using dimension 1 or -1.
The equivalent split(2), chunk(2), tensor_split(..., 2), and two ordinary
slices passed for this matrix. The combined patch passed all 36 cases.
See spellings.py and spellings-{stock,complete}.jsonl. These tests use
fresh compilations and disable caches to isolate the pattern match.

Recommended test placement for the value fix
read-fix-device-tests.patch is a standalone alternative to 01. It uses the
same numerical guard with two tests in test/inductor/test_torchinductor.py.
This places the checks beside the existing clone storage tests. Upstream's
CPU and MPS test discovery instantiated both without overriding device names.
All four tests failed without the guard, and all four passed with the guard.
This includes a loss and gradient comparison using default dynamic behavior.
The isolated 6cde747d96 runtime used pinned baee9fdf test sources. The patch
passed git apply --check against the pristine sources. See fixed-devices.log
and stock-devices-summary.log. Do not stack this variant and 01.
