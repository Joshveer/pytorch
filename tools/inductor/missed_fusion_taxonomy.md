# Taxonomy of missed fusion under dynamic shapes

This file classifies every fix on the `cse583/shape-relation-fusion` branch and
records the general mechanisms that replaced case-by-case fixes.

**For agents:** when you add a fix, add a row to the matching table (or a new
subtype, with its reason) and, if it fixes a new case, add it to that
category's "Covered cases". If the fix extends or bypasses a category's
general mechanism, update the mechanism description. Keep each row to one
line. Do not claim a case is a gap specific to dynamic shapes unless its test
compares against a static-shape compile (see "Open questions").

## Categories

Each case is classified at two levels: a category (A-D) and a subtype. The
"Dimensions" section below lists independent tags for finer analysis.

### A. Existing shape facts unused by fusion (no new guards)

ShapeEnv already holds the fact; an Inductor component compared shape
expressions structurally instead of asking what is known about them.

| Subtype | Fact | Where the gap was | Commits |
|---|---|---|---|
| A1 Symbolic simplification | divisibility, bounds, positive quotients | `SizeVarAllocator.simplify` kept `16*T*(C//8)`, symbolic/additive divisors, unit `Max`; `_simplify_with_ranges` left symbolic extents unbounded | 6345ea6, 884f6091, 8cab40f, 54faf83, 2e34687 |
| A2 Dependency/iteration matching across reshapes | product equality `A*B == C*D` | scheduler dep matching, `can_fuse`, node scheduling | bbcf6db, 2a0daa5, dd58f72, 2e34687, de07e92 |
| A3 Range splitting/tiling | exact quotient, product equality | `SIMDKernel._split_iteration_ranges` raised `CantSplit` | 7381c5c, 2e34687, de07e92 |
| A4 FX pattern side conditions | symbolic width equality | cat/split, slice-of-cat, batch-linear matchers required concrete ints or compared SymInts to FX nodes | ec00587, 2d44d6d, c18dc4d, a964bcc, 01d544c (shape keys) |
| A5 Loop reordering | size symbols in strides are not loop variables | `MemoryDep.decide_loop_order_to_match` read `d0 + s0*d1` as a broadcast | 4d38a65 |
| A6 Contiguous reshape strides | known contiguous layout and nondegenerate extents | `_reshape_view_helper` derived quotient strides when splitting 2-D inputs into higher ranks | 72fd32d0 |

**How A is generalized.** Instead of patching one structural `==` at a time,
every fusion and tiling extent comparison goes through
`SizeVarAllocator.statically_known_equals`. ShapeEnv's own reasoning
(replacements installed by reshape guards, e.g. `s94 -> (s27*s77)//s17`, plus
exact axioms) already proves the equalities fusion needs; the gap was callers
using `==`. The comparison sites:

- `codegen/simd.py`: `SIMDScheduling._numels_match` for every numel comparison
  in `can_fuse`, `generate_node_schedule`'s main-body check, the
  reduction/reduction `rnumel` check, and `tiling_prevents_reduction_fusion`
  (via `statically_known_list_equals`). Fact-proven equality also requires
  each node's ranges to split onto the kernel. `_split_iteration_ranges`
  splits a flat range exactly onto groups whose product it provably equals,
  or across `G` and `C//G` when `Mod(C, G) == 0` and `C != G`;
  `complete_partial_tiling` returns a unit factor when the tiling's product
  provably equals the kernel numel.
- `scheduler.py`: reshape dependency matching has no rank limit, scoring
  recognizes the producer/consumer pair in either order, and
  `_same_index_with_prefix_size` compares indices term by term over the loop
  variables (whole-expression `Eq` misses `d0*s94 + d1` vs
  `d0*((s27*s77)//s17) + d1`: the axiom lookup only matches whole sides).
- `sizevars.py`: `_simplify_with_ranges` drops a `ModularIndexing` modulus when
  a linear base's exact maximum is below the period and splits `(q*d + r)//d`
  to `q + r//d` for positive symbolic `d`. A symbol with a recorded
  `Mod(s, k) == 0` is also tried as `k*(s//k)` (`_divisible_symbol_forms`), and
  `statically_known_multiple_of` cancels symbolic denominators so the same
  facts hold at codegen.

Lesson: any code that divides one extent by another, or compares them with
`==`, assumes a single symbolic form. Route it through
`statically_known_equals`, and make sure facts used to decide fusion also hold
when codegen re-splits every node onto the final kernel groups (a divisibility
proof once crashed there with `CantSplit`). Check fusion changes with a
forward+backward run over several shapes, not only kernel counts.

Covered cases, each matching the static-shape kernel count:

- A realized producer feeding a pointwise consumer across a dynamic reshape
  (`TestReshapeExtentFusion`: 2 kernels before, 1 now).
- Independent reductions of a permuted input and its reshape
  (`TestParallelReductionFusion`, `permuted=True`: 2 before, 1 now), and its
  training forward, where the saved `x == amax` mask reads the amax with a
  differently written stride (2 before, 1 now).
- GroupNorm + SiLU with dynamic batch and spatial sizes
  (`TestDynamicGroupNormFusion`: 2 before, 1 now) and with a dynamic channel
  count, forward and backward (`test_group_norm_silu_dynamic_channels`: 6
  before, 5 now).
- An outer-dimension reduction feeding its epilogue, e.g.
  `x.amax(0, keepdim=True) * y` in training (forward 2 before, 1 now;
  backward 4 before, 2 now; `test_outer_dimension_reduction_epilogue_dynamic`).
  Static fuses it only in the loop-reorder round, which A5 had blocked.

A6 also matters after fusion. For a contiguous 2-D input and a symbolic
higher-rank target with all extents provably greater than one, the target
shape determines the strides. The fast path avoids intermediate divisibility
guards. Two different valid factorizations now reuse one Dynamo graph
(`test_dynamic_contiguous_view_reuses_graph`). The large M2 reduction
epilogue keeps one kernel and uses a flat output index.

### B. Speculative fusion (add a guard, keep the unfused fallback)

| Subtype | Guarded fact | Commits |
|---|---|---|
| B1 Blocked scheduler fusion (was: reduction to broadcast epilogue) | symbol equalities that make two nodes' extents equal (one conjunction, at most 4 terms) | 6345ea6, 8a2bf40, 1d207dc |
| B2 Horizontal matmul batching | batch-linear operand shapes equal | 01d544c |

**How B1 is generalized.** B1 was a post-grad FX pass that recognized one
pattern (a tagged reduction followed by pointwise consumers) and guarded
their trailing widths before lowering. It is replaced by one scheduler step,
`Scheduler._fuse_speculatively`, run after normal fusion, that applies to any
fusion blocked only by unproven symbol equalities:

- Candidates: pairs of nodes sharing a buffer (as in `get_possible_fusions`)
  whose extents (`numel * rnumel`) differ only by backed symbols.
  `SizeVarAllocator.blocking_symbol_equalities` cancels common factors and
  pairs the rest by the dimension each symbol was traced from (symbol names
  are hash-derived, not creation-ordered), e.g. `x[s0, s1, s2]` and
  `y[s0, s3, s4]` give `{s3: s1, s4: s2}`.
- Probe: `_can_fuse_impl` runs under `SizeVarAllocator.assume_equal_symbols`,
  which applies the pairing in `simplify` and `statically_known_true`, so the
  whole legality check (extents, range splitting, tiling, dependency matching)
  is decided as it would be after the guard. Loop mutations roll back through
  `_LoopMutationTracker`; sizevars caches are swapped for the probe, and
  tiling caches are cleared afterwards.
- Guard: the pair with the best `score_fusion_memory` is guarded once per graph
  (`guard_equal_symbols`), and fusion reruns with ordinary checks, so the cost
  model still decides. The trigger is the undecided comparison, not the hints:
  unequal-first streams record the negation and fuse after one recompile.
- Not applied under AOT compilation, without a Dynamo dispatcher, or once the
  ShapeEnv is frozen. A lazily compiled backward cannot add guards, but it sees
  the replacement a forward guard installed.

The probe relies on the category A comparison sites: once a guard makes two
extents equal, only fact-aware checks see it.

Costs: at most one extra recompile per graph when a stream mixes equal and
unequal sizes (each stream test asserts exactly two graphs). Probing is bounded
by `max_fusion_buffer_group_pairwise_attempts` per buffer and runs only for
pairs whose extents differ by symbols.

B2 (horizontal batching of extern matmuls) stays an FX rewrite: the scheduler
never fuses extern kernels, so this mechanism cannot reach it. It shares the
`speculation_shape_env` context checks.

Covered cases, each matching the static kernel count forward and backward,
with equal-first and unequal-first size streams
(`test_speculated_pattern_matches_static` and the earlier B1 tests):

- A row reduction feeding a broadcast epilogue over another input
  (`x.amax(-1, keepdim=True) * y`), the original B1 pattern.
- Full reductions (`y * x.amax()`) and index reductions
  (`y * x.argmax(-1, keepdim=True)`), which the FX pass refused (its tests
  listed them as unsupported).
- A reduction of the other operand (`x / y.sum(-1, keepdim=True)`) and softmax
  statistics.
- Sibling reductions over unrelated widths (`x.sum(-1) + y.sum(-1)`,
  `x.sum() + y.sum()`, middle-axis means), which the FX pass could not see.

Not speculated: leading-axis reductions, slices, and fusions needing more than
4 equalities (`test_unsupported_patterns_do_not_specialize`).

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

These depend on op semantics and are fixed case by case. Reduce per-case cost
with declarative rules (pattern, shape condition, replacement) that reuse the
shared helpers (`_has_only_layout_insensitive_users`, `_zero_based_mps_iota`,
fresh-storage clones). Equality saturation is the principled version.

### D. Enablers and infrastructure

- b6d5540: Metal bounds-check codegen bug exposed by unfold fusion.
- 884f6091 (part): invalidate simplification caches when shape facts change.
- 986da9d, ab7c022, 8c6a7a7: benchmarks and evidence.

## Dimensions

Tag each case on these independent dimensions:

1. Fact kind: symbol equality, product equality, divisibility, exact quotient,
   bounds (nonempty, fits int32), zero stride, tensor contents (iota).
2. Failure site: sympy simplifier, dependency matcher, loop reordering,
   backend `can_fuse` or node scheduling, range splitting, FX pattern side
   condition, lowering.
3. Fact provenance: recorded by tracing (view/reshape), user `torch._check`,
   or implied by op semantics.
4. Cost: none, or a guard plus a possible recompile.

## Remaining gaps

Every case in the static-vs-dynamic kernel-count harness
(`agent_space/diff_static_dynamic.py`, not committed) matches static on MPS and
CPU. Known exceptions and unchecked areas:

- Small reductions are unrolled into pointwise code when their static size is
  at most `unroll_reductions_threshold` (8); a symbolic size never is, so e.g.
  `y.sum()` over 3 elements stays a separate kernel. This is a lowering
  decision, not fusion legality; speculation (category B) could guard on a
  small size.
- Template prologue/epilogue numel checks are untested: MPS lowers matmul to an
  extern call, so this needs CUDA.
- Not dynamic-specific: a realized pointwise producer feeding a reduction
  across a reshape is not fused even with static shapes. With
  `loop_ordering_after_fusion`, the producer's loops (e.g. `[6, 10]`) are
  merged only after fusion and cannot be split onto the reduction's `[4, 15]`
  tiling. Fixing this needs loop merging (or div/mod re-indexing) before the
  compatibility check.

## Open questions

- B1 chooses one candidate per graph. With two independent product reductions,
  each feeding a broadcast over a different input, which width equality is most
  profitable to guard? `test_competing_product_reduction_guards` checks results
  across all four combinations of matching and mismatching widths. Comparing
  warm execution time with each guard forced separately is still open.

- Category C tests only check dynamic-shape kernel counts. Several patterns
  (e.g. `bincount(arange(n))`, `sort(arange(n))`) are probably also missed with
  static shapes, which would make them general algebraic simplifications, not
  dynamic-shape gaps. Add a static-compile control before reporting them.
- Prevalence: most C patterns look synthetic; measure how often they occur in
  real model graphs.
- CUDA validation is pending for the whole branch: many C fixes use
  profitability thresholds tuned on one Apple M5, and `test_loop_ordering`,
  `test_mix_order_reduction` and `test_perf` (which cover A5 and the fusion
  heuristics) only run with CUDA/Triton.
