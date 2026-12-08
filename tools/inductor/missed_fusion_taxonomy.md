# Taxonomy of missed fusion under dynamic shapes

This file classifies every fix on the `cse583/shape-relation-fusion` branch and
tracks the effort to replace case-by-case fixes with general mechanisms.

**For agents:** when you add a fix, add a row to the matching table (or a new
subtype, with its reason), and update "Generalization status" if the fix
extends or bypasses a general mechanism. Keep each row to one line. Do not
claim a case is a gap specific to dynamic shapes unless its test compares
against a static-shape compile (see "Open questions").

## Categories

Each case is classified at two levels: a category (A-D) and a subtype. The
"Dimensions" section below lists independent tags for finer analysis.

### A. Existing shape facts unused by fusion (no new guards)

ShapeEnv already holds the fact; an Inductor component compared shape
expressions structurally instead of asking what is known about them.

| Subtype | Fact | Where the gap was | Commits |
|---|---|---|---|
| A1 Symbolic simplification | divisibility, bounds, positive quotients | `SizeVarAllocator.simplify` kept `16*T*(C//8)`, symbolic/additive divisors, unit `Max` | 6345ea6, 884f6091, 8cab40f, 54faf83 |
| A2 Dependency/iteration matching across reshapes | product equality `A*B == C*D` | scheduler dep matching, `can_fuse`, node scheduling | bbcf6db, 2a0daa5, dd58f72, (this change, see below) |
| A3 Range splitting/tiling | exact quotient, product equality | `SIMDKernel._split_iteration_ranges` raised `CantSplit` | 7381c5c, (this change) |
| A4 FX pattern side conditions | symbolic width equality | cat/split, slice-of-cat, batch-linear matchers required concrete ints or compared SymInts to FX nodes | ec00587, 2d44d6d, c18dc4d, a964bcc, 01d544c (shape keys) |

### B. Speculative fusion (add a guard, keep the unfused fallback)

| Subtype | Guarded fact | Commits |
|---|---|---|
| B1 Reduction to broadcast epilogue | trailing widths equal (one conjunction, at most 4 terms) | 6345ea6, 8a2bf40 |
| B2 Horizontal matmul batching | batch-linear operand shapes equal | 01d544c |

### C. Shape-proven removal of a fusion barrier

The fix does not fuse across a barrier: a shape fact proves the barrier (a
scan, sort, scatter, extern matmul, histogram or oversized reduction) is an
identity, trivial, or reducible, and fusion follows. Almost all are restricted
to MPS and a specific dtype.

| Subtype | Key fact | Commits |
|---|---|---|
| C1 Degenerate broadcast axis | stride 0 and length > 0 (or > 1) | 94806f7, e274377, e7c913f, 315360f |
| C2 Full-range / iota identities | an `arange` exactly covers the domain | f773f2a, 7a06a39, 0db14dc, 9257b57, 77d9367, dea6c97, 96bc8e7, 72fcec2, 9a36363, 08703ca |
| C3 Round trips and order invariance | complete tiles/prepends, full-width permutation | 06a9972, 83eeae3, efeee49, b0acfcb |
| C4 Crop/select moved before a reduction | in-bounds slice of whole rows | 730563f, 4cce3c6, feed25f, 24ac42a |
| C5 Integer strength reduction | unit contraction, regular groups, last index | 39ec6aa, 76296f6, a155470, 071e83a |

### D. Enablers and infrastructure

- b6d5540: Metal bounds-check codegen bug exposed by unfold fusion.
- 884f6091 (part): invalidate simplification caches when shape facts change.
- 986da9d, ab7c022, 8c6a7a7: benchmarks and evidence.

## Dimensions

Tag each case on these independent dimensions:

1. Fact kind: symbol equality, product equality, divisibility, exact quotient,
   bounds (nonempty, fits int32), zero stride, tensor contents (iota).
2. Failure site: sympy simplifier, dependency matcher, backend `can_fuse` or
   node scheduling, range splitting, FX pattern side condition, lowering.
3. Fact provenance: recorded by tracing (view/reshape), user `torch._check`,
   or implied by op semantics.
4. Cost: none, or a guard plus a possible recompile.

## Generalization status

### A: one fact-aware extent comparison (in progress)

Most A fixes patched one structural `==` at a time. The general mechanism is a
single equality check, `SizeVarAllocator.statically_known_equals`, that every
fusion and tiling extent comparison goes through:

- `sizevars.py`: `statically_known_equals` is unchanged apart from a
  structural fast path. ShapeEnv's own reasoning (replacements installed by
  reshape guards, e.g. `s94 -> (s27*s77)//s17`, plus exact axioms) already
  proves the equalities fusion needs; the gap was callers using `==`. The
  narrower `known_equal_shape_products` is removed.
  - An earlier version added product equivalence classes (cancel common
    factors, transitivity, combine facts). Instrumented runs of the branch
    suites, `test_indexing`, `test_mps_basic`,
    `test_torchinductor_dynamic_shapes` and chained/batched reshape cases never
    needed it, so it was dropped. The patch is kept locally in
    `agent_space/product_equalities.patch`; revive it only with a case where
    `statically_known_true` fails.
- `codegen/simd.py`: `SIMDScheduling._numels_match` is used for every numel
  comparison in `can_fuse` (reduction/reduction, pointwise/pointwise,
  pointwise/reduction in both roles). Fact-proven equality also requires each
  node's ranges to split onto the kernel. `generate_node_schedule` uses the
  same check. `_split_iteration_ranges` splits a flat range exactly onto two
  groups whose product it provably equals. `complete_partial_tiling` returns
  a unit factor when the tiling's product provably equals the kernel numel;
  dividing differently factored extents otherwise produced a rational
  leftover (`s27*s77/(s17*s94)`) that `is_size_one_or_false` then guarded on,
  crashing guard printing.
- `scheduler.py`: reshape dependency matching has no rank limit, and scoring
  recognizes the producer/consumer pair in either order.
- Range splitting also uses divisibility and disequality guards: a size known
  to be a multiple of a group and known to differ from it is split across two
  groups (e.g. `C` over `G` and `C//G` when `Mod(C, G) == 0` and `C != G`).
- Index simplification (`_simplify_with_ranges`, subtype A1): a
  `ModularIndexing` whose base is linear in the iteration variables loses its
  modulus when the exact maximum is provably below the period, and
  `(q*d + r)//d` splits to `q + r//d` for a positive symbolic `d`. Before,
  symbolic iteration extents were treated as unbounded. Static shapes get this
  from concrete bounds.
- Memory dependency matching (`_same_index_with_prefix_size`): indices are
  compared term by term over the loop variables, each coefficient through
  `statically_known_equals`, so `d0*s94 + d1` matches `d0*((s27*s77)//s17) +
  d1` under the reshape guard. Whole-expression `Eq` does not find this: the
  axiom lookup only matches whole sides.
- Divisible symbols (subtype A2, canonical form): a symbol `s` with a recorded
  `Mod(s, k) == 0` can appear both as `s` and as `s//k` (group_norm's channels
  and channels per group). `SizeVarAllocator._divisible_symbol_forms` rewrites
  `s` as `k*(s//k)`; `statically_known_equals` uses it as a last resort, and
  `_simplify_with_ranges` keeps the rewritten result only if it has fewer
  floor/mod terms (mapping back to `s` afterwards). `ShapeEnv.simplify` folds
  `k*(s//k)` back into `s`, so the rewritten pass skips it.
  `statically_known_multiple_of` cancels symbolic denominators to an integer
  one (`s0*s1*s2 / (4*s2)` -> `s0*s1/4`) so the same facts apply.

Newly covered, each matching the static-shape kernel count:

- A realized producer feeding a pointwise consumer across a dynamic reshape
  (`TestReshapeExtentFusion`: 2 kernels at branch HEAD, 1 now).
- Independent reductions of a permuted input and its reshape
  (`TestParallelReductionFusion`, `permuted=True`: 2 kernels at HEAD, 1 now).
  The fact-proven reduction path no longer requires a shared row-major read.
- GroupNorm + SiLU with dynamic batch and spatial sizes, the common diffusion
  UNet block (`TestDynamicGroupNormFusion`: 2 kernels at HEAD, 1 now). The
  scheduler reindexes the epilogue onto the statistics reduction; the index
  simplification above makes the reindexed accesses contiguous, so the
  coalescing check no longer rolls the reindex back.
- GroupNorm + SiLU with a dynamic channel count, forward and backward
  (`test_group_norm_silu_dynamic_channels`: 6 kernels before, 5 now, the same
  as static).
- The training forward of `TestParallelReductionFusion` (2 kernels before, 1
  now, the same as static): the saved `x == amax` mask reads the amax with a
  differently written stride, which the term-by-term index match accepts, and
  the splitter now lets a range consume a group remainder it provably equals.

Validation (MPS, local source build) of the latest change:
`test_shape_relation_fusion`, `test_general_shape_fusion`,
`test_symbolic_batch_linear`, `test_indexing`, `test_mps_basic`,
`test_torchinductor_dynamic_shapes` and
`test_torchinductor_codegen_dynamic_shapes` pass.
`test_loop_ordering`, `test_mix_order_reduction` and `test_perf` need
CUDA/Triton and were not run.

Lesson for future changes: any code that divides one extent by another, or
compares them with `==`, assumes a single symbolic form. Route it through
`statically_known_equals` before allowing fact-proven fusion to reach it.
New facts used in fusion decisions must also hold at codegen, which re-splits
every node onto the final kernel groups: proving an index match with
divisibility facts once crashed there (`CantSplit` on `s0*s27*s53*s77` over
`4*s77`) until `statically_known_multiple_of` used the same facts. Check
fusion changes with a forward+backward run over several shapes, not only
kernel counts.

Follow-ups, checked with a static-vs-dynamic kernel-count harness (MPS and
CPU; `agent_space/diff_static_dynamic.py`, not committed):

- Reduction extents (`rnumel`) are still compared with `==`. No case found:
  reductions of the same rows written as `W` and as a reshape `(c, d)` already
  match static.
- CPU (C++) backend `can_fuse`: no case found; every harness case matches
  static on CPU.
- Template prologue/epilogue numel checks: untested; MPS lowers matmul to an
  extern call, so this needs CUDA.
- Remaining structural `==` size checks elsewhere: audit only when the
  harness finds a gap; most turned out not to block any case.
- Every harness case now matches static on MPS and CPU.

### B: speculate on blocked fusion checks (deferred)

Proposed: record `statically_known_*` queries that come back unknown and cause
a `can_fuse` rejection, rank them by bytes saved, and turn a budgeted few into
`guard_or_false` guards with the existing fallback. The trigger must be the
undecided comparison, not the trace-time hints, or unequal-first input streams
never speculate. Explain how this differs from Dynamo duck shaping.

### C: case by case

These depend on op semantics. Reduce per-case cost with declarative rules
(pattern, shape condition, replacement) that reuse the shared helpers
(`_has_only_layout_insensitive_users`, `_zero_based_mps_iota`, fresh-storage
clones). Equality saturation is the principled version.

## Other dynamic-only differences found along the way

- Small reductions are unrolled into pointwise code when their static size is
  at most `unroll_reductions_threshold` (8); a symbolic size never is, so e.g.
  `y.sum()` over 3 elements stays a separate kernel. This is a lowering
  decision, not fusion legality; speculation (category B) could guard on a
  small size.

## General (not dynamic-specific) gaps found along the way

- A realized pointwise producer feeding a reduction across a reshape is not
  fused even with static shapes: with `loop_ordering_after_fusion`, the
  producer's loops (e.g. `[6, 10]`) are merged only after fusion and cannot be
  split onto the reduction's `[4, 15]` tiling. Fixing this needs loop merging
  (or div/mod re-indexing) before the compatibility check.

## Open questions

- Category C tests only check dynamic-shape kernel counts. Several patterns
  (e.g. `bincount(arange(n))`, `sort(arange(n))`) are probably also missed with
  static shapes, which would make them general algebraic simplifications, not
  dynamic-shape gaps. Add a static-compile control before reporting them.
- Prevalence: most C patterns look synthetic; measure how often they occur in
  real model graphs.
- Many C fixes use profitability thresholds tuned on one Apple M5; CUDA
  validation is pending for the whole branch.
