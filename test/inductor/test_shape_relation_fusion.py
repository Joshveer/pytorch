# Owner(s): ["module: inductor"]
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import sympy

import torch
import torch.nn.functional as F
from torch._dynamo.source import LocalSource
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters
from torch._guards import compile_context, CompileContext, tracing, TracingContext
from torch._inductor import config
from torch._inductor.codegen.simd import CantSplit, SIMDKernel, SIMDScheduling
from torch._inductor.dependencies import MemoryDep
from torch._inductor.fx_passes.shape_relation_fusion import (
    guard_reduction_shape_equality,
)
from torch._inductor.graph import GraphLowering
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.tiling_utils import get_pw_red_splits
from torch._inductor.utils import fresh_cache, run_and_get_code
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.utils._sympy.functions import FloorDiv, Max, Mod, ModularIndexing
from torch.utils._sympy.value_ranges import ValueRanges


class TestShapeRelationSimplify(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("lower", [0, 2, 4])
    @parametrize("divisible", [False, True])
    def test_unit_max_uses_proof(self, lower, divisible):
        env = ShapeEnv()
        h = env.create_unbacked_symint().node.expr
        env.constrain_symbol_range(h, lower, 64)
        if divisible:
            env._maybe_guard_rel(sympy.Eq(Mod(h, 4), 0))
        sv = SizeVarAllocator(env)
        q = FloorDiv(h, 4)
        before = (list(env.guards), dict(env.replacements), set(env.divisible))
        result = sv.simplify(Max(1, q))
        proved_positive = lower >= 4 or (lower > 0 and divisible)
        self.assertEqual(result, q if proved_positive else Max(1, q))
        for value in range(lower, 65):
            if not divisible or value % 4 == 0:
                self.assertEqual(result.subs(h, value), Max(1, q).subs(h, value))
        self.assertEqual(
            before, (list(env.guards), dict(env.replacements), set(env.divisible))
        )

    def test_scaled_divisibility_and_range_split(self):
        env = ShapeEnv()
        h = env.create_unbacked_symint().node.expr
        other = env.create_unbacked_symint().node.expr
        env.constrain_symbol_range(h, 2, 64)
        sv = SizeVarAllocator(env)
        q = FloorDiv(h, 4)
        with V.set_graph_handler(SimpleNamespace(sizevars=sv)):
            with self.assertRaises(CantSplit):
                SIMDKernel._split_iteration_ranges([8 * h], [[32, q]])
            env._maybe_guard_rel(sympy.Eq(Mod(h, 4), 0))
            before = (list(env.guards), dict(env.replacements), set(env.divisible))
            self.assertTrue(sv.statically_known_multiple_of(2048 * h, 8192))
            self.assertFalse(sv.statically_known_multiple_of(2048 * h, 6144))
            self.assertFalse(sv.statically_known_multiple_of(2048 * other, 8192))
            ranges, getters = SIMDKernel._split_iteration_ranges([8 * h], [[32, q]])
            self.assertEqual(ranges, [[32, q]])
            for value in range(4, 65, 4):
                coordinates = [
                    tuple(f([i, j]) for f in getters[0])
                    for i in range(32)
                    for j in range(value // 4)
                ]
                self.assertEqual(
                    [i * (value // 4) + j for i, j in coordinates],
                    list(range(8 * value)),
                )
            self.assertEqual(
                before, (list(env.guards), dict(env.replacements), set(env.divisible))
            )

    def test_group_equality_and_dependency_normalization(self):
        env = ShapeEnv()
        h = env.create_unbacked_symint().node.expr
        env.constrain_symbol_range(h, 2, 64)
        env._maybe_guard_rel(sympy.Eq(Mod(h, 4), 0))
        sv = SizeVarAllocator(env)
        self.assertTrue(sv.statically_known_equals((h, 1), (h, 1)))
        self.assertFalse(sv.statically_known_equals((h, 1), (h, 2)))
        q = FloorDiv(h, 4)
        i, j, k = sympy.symbols("i j k", integer=True, nonnegative=True)
        with V.set_graph_handler(SimpleNamespace(sizevars=sv)):
            self.assertTrue(sv.statically_known_equals(32 * q, 8 * h))
            node = SimpleNamespace(
                is_reduction=lambda: False,
                _body=SimpleNamespace(
                    sizes=([32, q], []), iter_vars=[i, j], reduce_vars=[]
                ),
            )
            self.assertEqual(
                get_pw_red_splits(node, 8 * h, sympy.Integer(16)),
                (([i, j], [32, q]), ([], [])),
            )
            flat = MemoryDep("buf", i * h + j, (i, j), (8, h)).normalize()
            split = MemoryDep(
                "buf", i * h + j * q + k, (i, j, k), (8, 4, q)
            ).normalize()
            shifted = MemoryDep(
                "buf", i * h + j * q + k + 1, (i, j, k), (8, 4, q)
            ).normalize()
            self.assertEqual(flat, split)
            self.assertNotEqual(flat, shifted)

    def test_cache_tracks_new_divisibility_and_bounds(self):
        env = ShapeEnv()
        h = env.create_unbacked_symint().node.expr
        env.constrain_symbol_range(h, 2, 64)
        sv = SizeVarAllocator(env)
        q = FloorDiv(h, 4)
        i, j, k = sympy.symbols("i j k", integer=True, nonnegative=True)
        self.assertEqual(sv.simplify_with_ranges(Max(1, q), {}), Max(1, q))
        before_sizes = sv._simplify_loops([i, j, k], [8, 4, q], [i * h + j * q + k])[0]
        env._maybe_guard_rel(sympy.Eq(Mod(h, 4), 0))
        self.assertEqual(sv.simplify_with_ranges(Max(1, q), {}), q)
        self.assertNotEqual(before_sizes, [8 * h])
        self.assertEqual(
            sv._simplify_loops([i, j, k], [8, 4, q], [i * h + j * q + k])[0], [8 * h]
        )
        other = env.create_unbacked_symint().node.expr
        env.constrain_symbol_range(other, 2, 64)
        expr = Max(1, FloorDiv(other, 4))
        self.assertEqual(sv.stride_vars(i * expr, [i]), [expr])
        env.constrain_symbol_range(other, 4, 64)
        self.assertEqual(sv.stride_vars(i * expr, [i]), [FloorDiv(other, 4)])

    @parametrize("divisor", [2, 4, 8, 16])
    def test_proven_divisibility_cancels_product(self, divisor):
        env = ShapeEnv()
        c = env.create_unbacked_symint().node.expr
        t = env.create_unbacked_symint().node.expr
        env.constrain_symbol_range(c, 0, 1024)
        env.constrain_symbol_range(t, 0, 1024)
        sv = SizeVarAllocator(env)
        expr = 2 * divisor * t * FloorDiv(c, divisor)
        self.assertEqual(sv.simplify(expr), expr)
        env._maybe_guard_rel(sympy.Eq(Mod(c, divisor), 0))
        before = (list(env.guards), dict(env.replacements), set(env.divisible))
        self.assertEqual(sv.simplify(expr), 2 * t * c)
        # Exercise the actual grouping entry point, not just the helper.
        with V.set_graph_handler(SimpleNamespace(sizevars=sv)):
            self.assertEqual(
                SIMDScheduling.group_fn(
                    None, [[2, t, divisor, FloorDiv(c, divisor)], []]
                ),
                (2 * t * c, 1),
            )
        self.assertEqual(
            before, (list(env.guards), dict(env.replacements), set(env.divisible))
        )

    def test_missing_or_unrelated_fact_does_not_cancel(self):
        env = ShapeEnv()
        c = env.create_unbacked_symint().node.expr
        sv = SizeVarAllocator(env)
        expr = 8 * FloorDiv(c, 8)
        self.assertEqual(sv.simplify(expr), expr)
        env._maybe_guard_rel(sympy.Eq(Mod(c, 3), 0))
        self.assertEqual(sv.simplify(expr), expr)
        # 9 satisfies the known fact but not the proposed cancellation.
        self.assertEqual(sv.simplify(expr).subs(c, 9), 8)

    @parametrize("kind", ["single", "grouped", "additive"])
    def test_symbolic_divisor_requires_proven_positive_factors(self, kind):
        env = ShapeEnv()
        c, h, j = sympy.symbols("s0 s1 s2", integer=True, positive=True)
        env.var_to_range[c] = ValueRanges(0, 1024)
        env.var_to_range[h] = env.var_to_range[j] = ValueRanges(2, 64)
        divisor = {"single": h, "grouped": h * j, "additive": h + j}[kind]
        quotient = FloorDiv(c, divisor)
        expr = sympy.expand(2 * divisor * quotient)
        sv = SizeVarAllocator(env)

        env.divisible.add(Mod(c, 3))
        self.assertEqual(sv.simplify(expr), expr)
        env.divisible.add(Mod(c, divisor))
        before = (list(env.guards), dict(env.replacements), set(env.divisible))
        self.assertEqual(sv.simplify(expr), 2 * c)
        self.assertEqual(sv.simplify(quotient), quotient)
        if kind == "additive":
            self.assertEqual(sv.simplify(expr + h), 2 * c + h)
            incomplete = expr + h * quotient
            self.assertEqual(sv.simplify(incomplete), incomplete)
        self.assertEqual(
            before, (list(env.guards), dict(env.replacements), set(env.divisible))
        )
        env.var_to_range[h] = ValueRanges(0, 64)
        self.assertEqual(sv.simplify(expr), expr)
        env.var_to_range[h] = ValueRanges(2, 64)
        env.num_deferred_runtime_asserts = 1
        self.assertEqual(sv.simplify(expr), expr)

    def test_do_not_cancel_partial_coefficient_or_unknown_symbol(self):
        env = ShapeEnv()
        c = env.create_unbacked_symint().node.expr
        other = env.create_unbacked_symint().node.expr
        sv = SizeVarAllocator(env)
        env._maybe_guard_rel(sympy.Eq(Mod(c, 8), 0))
        self.assertEqual(sv.simplify(4 * FloorDiv(c, 8)), 4 * FloorDiv(c, 8))
        self.assertEqual(sv.simplify(8 * FloorDiv(other, 8)), 8 * FloorDiv(other, 8))
        self.assertFalse(sv.statically_known_equals(c, other))

    def test_nested_products_and_nonmultiples(self):
        env = ShapeEnv()
        c = env.create_unbacked_symint().node.expr
        sv = SizeVarAllocator(env)
        env._maybe_guard_rel(sympy.Eq(Mod(c, 8), 0))
        expr = (16 * FloorDiv(c, 8) + 3) ** 2
        result = sv.simplify(expr)
        for value in range(0, 1025, 8):
            self.assertEqual(result.subs(c, value), expr.subs(c, value))

    @staticmethod
    def _reshape_facts():
        env = ShapeEnv()
        hints = dict(a=6, b=10, c=4, d=15, g=21)
        s = SimpleNamespace(
            **{
                name: env.create_symbol(
                    hint, LocalSource(name), dynamic_dim=DimDynamic.DYNAMIC
                )
                for name, hint in hints.items()
            }
        )
        # The guard a reshape from (a, b) to (c, d) records.
        env.evaluate_expr(sympy.Eq(s.a * s.b, s.c * s.d))
        return env, s

    def test_reshape_fact_proves_equal_extents(self):
        env, s = self._reshape_facts()
        sv = SizeVarAllocator(env)
        before = (list(env.guards), dict(env.replacements))
        self.assertTrue(sv.statically_known_equals(s.a * s.b, s.c * s.d))
        self.assertTrue(sv.statically_known_equals(s.c * s.d, s.a * s.b))
        self.assertFalse(sv.statically_known_equals(s.a * s.b, s.c * s.g))
        self.assertFalse(sv.statically_known_equals(s.a * s.c, s.b * s.d))
        self.assertEqual(before, (list(env.guards), dict(env.replacements)))

    def test_symbolic_extent_index_simplification(self):
        env = ShapeEnv()
        a, b, c = (
            env.create_symbol(hint, LocalSource(name), dynamic_dim=DimDynamic.DYNAMIC)
            for name, hint in (("a", 12), ("b", 13), ("c", 2))
        )
        sv = SizeVarAllocator(env)
        d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
        rows = a * b
        # A pointwise loop reindexed onto group_norm's [8*c, 8*rows] reduction.
        expr = rows * ModularIndexing(8 * d0 * rows + d1, rows, 64 * c)
        expr += ModularIndexing(d1, 1, rows)
        ranges = {d0: 8 * c, d1: 8 * rows}
        self.assertEqual(sv._simplify_with_ranges(expr, ranges), 8 * d0 * rows + d1)
        quotient = FloorDiv(8 * d0 * rows + d1, rows)
        self.assertEqual(
            sv._simplify_with_ranges(quotient, ranges), 8 * d0 + FloorDiv(d1, rows)
        )
        # One more row exceeds the period, so the modulus must stay.
        longer = {d0: 8 * c + 1, d1: 8 * rows}
        self.assertTrue(sv._simplify_with_ranges(expr, longer).has(ModularIndexing))

    def test_split_flat_range_onto_proven_product(self):
        env, s = self._reshape_facts()
        sv = SizeVarAllocator(env)
        with V.set_graph_handler(SimpleNamespace(sizevars=sv)):
            ranges, getters = SIMDKernel._split_iteration_ranges(
                [s.c, s.d], [[s.a * s.b], []]
            )
            self.assertEqual(ranges, [[s.c], [s.d]])
            i, j = sympy.symbols("i j", integer=True, nonnegative=True)
            self.assertEqual(getters[0][0]([i, j]), s.d * i + j)
            with self.assertRaises(CantSplit):
                SIMDKernel._split_iteration_ranges([s.c, s.g], [[s.a * s.b], []])

    def test_divisible_symbol_forms(self):
        env = ShapeEnv()
        n, c, h = (
            env.create_symbol(hint, LocalSource(name), dynamic_dim=DimDynamic.DYNAMIC)
            for name, hint in (("n", 3), ("c", 8), ("h", 10))
        )
        # The guard group_norm records for 4 groups.
        env.evaluate_expr(sympy.Eq(Mod(c, 4), 0))
        sv = SizeVarAllocator(env)
        per_group, numel = FloorDiv(c, 4), n * c * h
        self.assertTrue(
            sv.statically_known_equals(FloorDiv(numel, 4), n * h * per_group)
        )
        self.assertFalse(
            sv.statically_known_equals(FloorDiv(numel, 8), n * h * per_group)
        )
        self.assertTrue(sv.statically_known_multiple_of(numel, 4 * n))
        self.assertFalse(sv.statically_known_multiple_of(numel, 8 * n))
        # An elementwise loop over [n, c, h] reindexed onto group_norm's
        # [4*n, h*(c//4)] statistics rows reads the statistics at row d0.
        d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
        flat = d0 * h * per_group + d1
        index = 4 * FloorDiv(flat, c * h) + FloorDiv(
            ModularIndexing(flat, h, c), per_group
        )
        ranges = {d0: 4 * n, d1: h * per_group}
        self.assertEqual(sv._simplify_with_ranges(index, ranges), d0)


class TestSplitHeadFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["single", "grouped", "additive", "expanded"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_symbolic_head_count(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, shape):
            batch, tokens, channels = x.shape
            heads = shape.size(0)
            if kind == "grouped":
                heads *= shape.size(1)
            elif kind == "additive":
                heads += shape.size(1)
            softmax = x.softmax(-1)
            if kind == "expanded":
                dims = (batch, tokens, heads, channels // heads)
                return softmax.view(*dims, 1).expand(*dims, 2) * 2
            return softmax.view(batch, tokens, heads, channels // heads) * 2

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        expected_kernels = 1 + int(training) + int(kind == "expanded")
        channels = (160, 240, 234) if kind == "additive" else (144, 240, 216)
        for width, (tokens, heads, groups) in zip(
            channels, ((19, 6, 4), (23, 5, 3), (17, 9, 4)), strict=True
        ):
            x = torch.randn(2, tokens, width, device=device, requires_grad=training)
            shape = torch.empty(heads, groups, device=device)
            for tensor, dims in ((x, (1, 2)), (shape, (0, 1))):
                for dim in dims:
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, shape)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    expected_kernels,
                )
            else:
                actual = compiled(x, shape)
            expected = fn(x, shape)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )
        self.assertEqual(counter.frame_count, 1)

        invalid = torch.randn(2, 17, 217, device=device, requires_grad=training)
        with self.assertRaisesRegex(RuntimeError, "invalid for input of size"):
            compiled(invalid, shape)

    @parametrize("kind", ["softmax", "rmsnorm", "layernorm"])
    def test_dynamic_split_forward_backward(self, device, kind):
        def fn(x):
            b, t, c = x.shape
            if kind == "softmax":
                y = x.softmax(-1)
            elif kind == "rmsnorm":
                y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            else:
                y = torch.nn.functional.layer_norm(x, (c,))
            return y.view(b, t, 8, c // 8) * 2

        torch._dynamo.reset()
        with config.patch(force_disable_caches=True):
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            for width in (128, 256, 24, 8):
                x = torch.randn(2, 17, width, device=device, requires_grad=True)
                torch._dynamo.mark_dynamic(x, 1)
                # The singleton head width may specialize.
                if width != 8:
                    torch._dynamo.mark_dynamic(x, 2)
                actual = compiled(x)
                expected = fn(x)
                self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
                weight = torch.randn_like(expected)
                actual_grad = torch.autograd.grad(actual, x, weight)[0]
                expected_grad = torch.autograd.grad(expected, x, weight)[0]
                self.assertEqual(actual_grad, expected_grad, atol=2e-4, rtol=2e-4)

    @parametrize(
        "source,target",
        [
            ((6, 10), (4, 15)),
            ((6, 10), (3, 4, 5)),
            ((3, 4, 5), (6, 10)),
            ((3, 4, 10), (2, 5, 12)),
        ],
    )
    def test_dynamic_reshape_reduction_epilogue(self, device, source, target):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, y):
            return x.amax(-1).reshape(y.shape) + y

        x = torch.randn(*source, 32, device=device)
        y = torch.randn(*target, device=device)
        for tensor in (x, y):
            for dim in range(tensor.ndim):
                torch._dynamo.mark_dynamic(tensor, dim)

        torch._dynamo.reset()
        with config.patch(force_disable_caches=True):
            compiled = torch.compile(fn, fullgraph=True)
            actual, codes = run_and_get_code(compiled, x, y)
            self.assertEqual(actual, fn(x, y))
            self.assertEqual(sum(c.count("= async_compile.metal(") for c in codes), 1)

            # The backward graph may not receive all the outer shape symbols.
            x.requires_grad_()
            y.requires_grad_()
            weights = torch.randn_like(y)
            actual = torch.autograd.grad(compiled(x, y), (x, y), weights)
            expected = torch.autograd.grad(fn(x, y), (x, y), weights)
            self.assertEqual(actual, expected)

    def test_one_dynamic_softmax_split_kernel(self, device):
        if torch.device(device).type == "cpu":
            self.skipTest("Kernel-count regression is for SIMD GPU backends")

        def fn(x):
            b, t, c = x.shape
            return x.softmax(-1).view(b, t, 8, c // 8) * 2

        torch._dynamo.reset()
        x = torch.randn(2, 512, 512, device=device)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(x, 2)
        with config.patch(force_disable_caches=True):
            actual, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(actual, fn(x), atol=1e-4, rtol=1e-4)
        backend = "metal" if torch.device(device).type == "mps" else "triton"
        self.assertEqual(
            sum(code.count(f"= async_compile.{backend}(") for code in codes), 1
        )


class TestDynamicCatSplitFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("shift", [0, 1])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_reduction_epilogues(self, device, shift, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, y):
            joined = torch.cat((x.sum(-1), y.amax(-1)), dim=1)
            a, b = joined.split([x.size(1) - shift, y.size(1) + shift], dim=1)
            return a.sin(), b.cos()

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        expected_kernels = (4 if shift else 2) + (2 if training else 0)
        for rows, left, right, width in ((17, 31, 47, 16), (19, 23, 59, 32)):
            inputs = tuple(
                torch.randn(rows, size, width, device=device, requires_grad=training)
                for size in (left, right)
            )
            for tensor in inputs:
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, *inputs)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    expected_kernels,
                )
            else:
                actual = compiled(*inputs)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(*inputs)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                grads = tuple(torch.randn_like(out) for out in expected)
                self.assertEqual(
                    torch.autograd.grad(actual, inputs, grads),
                    torch.autograd.grad(expected, inputs, grads),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("kind", ["equal", "tail", "shifted"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_scalar_split_reduction_epilogues(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, y):
            if kind == "equal":
                torch._check(y.size(1) == x.size(1))
            elif kind == "shifted":
                torch._check(y.size(1) < x.size(1))
            else:
                torch._check(y.size(1) <= x.size(1))
            joined = torch.cat((x.sum(-1), y.amax(-1)), dim=1)
            size = x.size(1) - int(kind == "shifted")
            a, b = joined.split(size, dim=1)
            return a.sin(), b.cos()

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        expected_kernels = 6 if training else (4 if kind == "shifted" else 2)
        for rows, left, right, width in ((17, 31, 23, 32), (19, 37, 17, 48)):
            sizes = (left, left if kind == "equal" else right)
            inputs = tuple(
                torch.randn(rows, size, width, device=device, requires_grad=training)
                for size in sizes
            )
            for tensor in inputs:
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, *inputs)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    expected_kernels,
                )
            else:
                actual = compiled(*inputs)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(*inputs)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weights = tuple(torch.randn_like(out) for out in expected)
                self.assertEqual(
                    torch.autograd.grad(actual, inputs, weights),
                    torch.autograd.grad(expected, inputs, weights),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("scalar", [False, True])
    @config.patch(force_disable_caches=True)
    def test_mixed_dtype(self, device, scalar):
        def fn(x, y):
            if scalar:
                torch._check(y.size(1) <= x.size(1))
            size = x.size(1) if scalar else [x.size(1), y.size(1)]
            a, b = torch.cat((x, y), dim=1).split(size, dim=1)
            return a + 1, b + 1

        x = torch.randint(-5, 6, (17, 31), device=device, dtype=torch.int32)
        y = torch.randn(17, 23, device=device, dtype=torch.float32)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(y, 1)
        self.assertEqual(torch.compile(fn, fullgraph=True)(x, y), fn(x, y))

    @parametrize("scalar", [False, True])
    @config.patch(force_disable_caches=True)
    def test_layout_sensitive_pointwise_consumer(self, device, scalar):
        def fn(x, y):
            if scalar:
                torch._check(y.size(1) <= x.size(1))
            size = x.size(1) if scalar else [x.size(1), y.size(1)]
            a, _ = torch.cat((x, y), dim=1).split(size, dim=1)
            return a.sin().as_strided((2, 2), (3, 1))

        x = torch.linspace(-2, 2, 17 * 31, device=device).reshape(31, 17).T
        y = torch.randn(17, 23, device=device)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(y, 1)
        self.assertEqual(torch.compile(fn, fullgraph=True)(x, y), fn(x, y))

    @parametrize("scalar", [False, True])
    @config.patch(force_disable_caches=True)
    def test_escaped_split_views(self, device, scalar):
        def fn(x, y):
            if scalar:
                torch._check(y.size(1) <= x.size(1))
            size = x.size(1) if scalar else [x.size(1), y.size(1)]
            a, b = torch.cat((x, y), dim=1).split(size, dim=1)
            return a, b, a.sin()

        x = torch.randn(31, 17, device=device).T
        y = torch.randn(23, 17, device=device).T
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(y, 1)
        actual = torch.compile(fn, fullgraph=True)(x, y)
        expected = fn(x, y)
        self.assertEqual(actual, expected)
        for out, eager_out in zip(actual[:2], expected[:2]):
            self.assertEqual(out.stride(), eager_out.stride())
            self.assertEqual(out.storage_offset(), eager_out.storage_offset())
        storage = actual[0].untyped_storage().data_ptr()
        self.assertEqual(storage, actual[1].untyped_storage().data_ptr())
        self.assertNotEqual(storage, x.untyped_storage().data_ptr())
        self.assertNotEqual(storage, y.untyped_storage().data_ptr())


class TestCatSegmentFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["exact", "shifted", "live_cat"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_reduction_epilogue(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, y, z):
            joined = torch.cat((x.sum(-1), y.amax(-1), z.sum(-1)), dim=1)
            start = x.size(1) - int(kind == "shifted")
            selected = torch.ops.aten.slice.Tensor(
                joined, 1, start, x.size(1) + y.size(1)
            ).sin()
            return (selected, joined.cos()) if kind == "live_cat" else (selected,)

        expected_launches = (
            (7 if kind == "live_cat" else 6)
            if training
            else {"exact": 1, "shifted": 4, "live_cat": 5}[kind]
        )
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for rows, widths, reduction in (
            (17, (31, 47, 23), 32),
            (19, (37, 29, 53), 48),
        ):
            inputs = tuple(
                torch.randn(
                    rows, width, reduction, device=device, requires_grad=training
                )
                for width in widths
            )
            for tensor in inputs:
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, *inputs)
                self.assertEqual(
                    sum(
                        line.lstrip()
                        .partition("(")[0]
                        .removeprefix("generated_kernel_")
                        .isdigit()
                        for code in codes
                        for line in code.splitlines()
                    ),
                    expected_launches,
                )
            else:
                actual = compiled(*inputs)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(*inputs)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                grads = tuple(torch.randn_like(out) for out in expected)
                self.assertEqual(
                    torch.autograd.grad(actual, inputs, grads),
                    torch.autograd.grad(expected, inputs, grads),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("kind", ["strided", "promoted", "escaped", "layout"])
    @config.patch(force_disable_caches=True)
    def test_preserves_observable_slice_semantics(self, device, kind):
        def fn(x, y, z):
            joined = torch.cat((x, y, z), dim=1)
            step = 2 if kind == "strided" else 1
            selected = joined[:, x.size(1) : x.size(1) + y.size(1) : step]
            if kind == "escaped":
                return selected
            if kind == "promoted":
                return selected + 1
            result = selected.sin()
            if kind == "layout":
                return result.as_strided((2, 2), (3, 1))
            return result

        x = torch.randn(17, 23, device=device)
        z = torch.randn(17, 19, device=device)
        if kind == "promoted":
            y = torch.randint(-5, 6, (17, 31), device=device, dtype=torch.int32)
        else:
            y = torch.linspace(-2, 2, 17 * 31, device=device).reshape(31, 17).T
        for tensor in (x, y, z):
            torch._dynamo.mark_dynamic(tensor, 1)
        actual = torch.compile(fn, fullgraph=True)(x, y, z)
        expected = fn(x, y, z)
        self.assertEqual(actual, expected)
        if kind == "escaped":
            self.assertEqual(actual.stride(), expected.stride())
            self.assertEqual(actual.storage_offset(), expected.storage_offset())
            self.assertNotEqual(
                actual.untyped_storage().data_ptr(), y.untyped_storage().data_ptr()
            )

    @config.patch(force_disable_caches=True)
    def test_cat_snapshot_survives_input_mutation(self, device):
        def fn(x, y, z):
            joined = torch.cat((x, y, z), dim=1)
            selected = joined[:, x.size(1) : x.size(1) + y.size(1)]
            y.add_(3)
            return selected.sin()

        x, y, z = (torch.randn(17, width, device=device) for width in (23, 31, 19))
        eager_y = y.clone()
        for tensor in (x, y, z):
            torch._dynamo.mark_dynamic(tensor, 1)
        self.assertEqual(torch.compile(fn, fullgraph=True)(x, y, z), fn(x, eager_y, z))
        self.assertEqual(y, eager_y)


class TestBroadcastExtremaFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["max_last", "max_first", "min_last", "varying", "clone"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_dynamic_reduction_epilogue(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, ref):
            reduced = x.sum(-1)
            if kind == "max_first":
                return reduced.unsqueeze(0).expand(ref.size(0), -1, -1).amax(0).sin()
            if kind == "varying":
                return (reduced.unsqueeze(-1) + ref).amax(-1).sin()
            expanded = reduced.unsqueeze(-1).expand(-1, -1, ref.size(0))
            if kind == "clone":
                expanded = expanded.clone()
            result = expanded.amin(-1) if kind == "min_last" else expanded.amax(-1)
            return result.sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        expected_kernels = 1 + int(training) + int(kind in ("varying", "clone"))
        for rows, cols, width, repeat in ((7, 11, 31, 17), (9, 13, 27, 19)):
            x = torch.randn(rows, cols, width, device=device, requires_grad=training)
            ref = torch.randn(repeat, device=device)
            for tensor in (x, ref):
                for dim in range(tensor.ndim):
                    torch._dynamo.maybe_mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, ref)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    expected_kernels,
                )
            else:
                actual = compiled(x, ref)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, ref)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual.stride(), expected.stride())
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("maximum", [False, True])
    @config.patch(force_disable_caches=True)
    def test_special_values_fresh_storage_and_empty_extent(self, device, maximum):
        def fn(x, ref):
            source = x.amax(-1) if maximum else x.amin(-1)
            expanded = source.unsqueeze(-1).expand(-1, -1, ref.size(0))
            return source, expanded.amax(-1) if maximum else expanded.amin(-1)

        x = (
            torch.tensor(
                [-0.0, 0.0, float("inf"), float("-inf"), float("nan"), 37.0],
                device=device,
            )
            .reshape(2, 3, 1)
            .expand(2, 3, 31)
            .contiguous()
        )
        ref = torch.empty(17, device=device)
        for tensor in (x, ref):
            for dim in range(tensor.ndim):
                torch._dynamo.maybe_mark_dynamic(tensor, dim)
        compiled = torch.compile(fn, fullgraph=True, dynamic=True)
        source, actual = compiled(x, ref)
        _, expected = fn(x, ref)
        self.assertEqual(actual, expected, equal_nan=True)
        self.assertEqual(actual.signbit(), expected.signbit())
        self.assertEqual(actual.stride(), expected.stride())
        self.assertFalse(torch._C._is_alias_of(source, actual))
        for evaluate in (fn, compiled):
            with self.assertRaises((RuntimeError, IndexError)):
                evaluate(x, ref[:0])


class TestBroadcastSumFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["bounded", "unbounded", "varying"])
    @config.patch(force_disable_caches=True)
    def test_dynamic_int32_sum(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, ref):
            row = x.sum(-1, dtype=torch.int32)
            if kind == "varying":
                repeated = row.unsqueeze(-1) + ref
            else:
                repeated = row.unsqueeze(-1).expand(-1, -1, ref.size(0))
            return repeated.sum(-1, dtype=torch.int32) * 7

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for shape, repeat in (((7, 11, 31), 17), ((9, 13, 19), 7)):
            x = torch.randint(-(2**31), 2**31, shape, dtype=torch.int32, device=device)
            ref = torch.randint(-100, 100, (repeat,), dtype=torch.int32, device=device)
            for dim in range(x.ndim):
                torch._dynamo.mark_dynamic(x, dim)
            limits = {"min": 2, "max": 64} if kind == "bounded" else {}
            torch._dynamo.mark_dynamic(ref, 0, **limits)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, ref)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    1 if kind == "bounded" else 2,
                )
            else:
                actual = compiled(x, ref)
            self.assertEqual(counter.frame_count, 1)
            self.assertEqual(actual, fn(x, ref))
            self.assertEqual(actual.dtype, torch.int32)
            if kind != "varying":
                wide = x.sum(-1, dtype=torch.int32).to(torch.int64) * repeat * 7
                self.assertTrue((wide.abs() > 2**31).any().item())
                self.assertEqual(actual, wide.to(torch.int32))

    @parametrize("dtype", [None, torch.int32])
    @config.patch(force_disable_caches=True)
    def test_offset_leading_axis_keepdim(self, device, dtype):
        def fn(x, ref):
            sliced = x[:, 1:]
            repeated = sliced.unsqueeze(0).expand(ref.size(0), -1, -1)
            return repeated.sum(0, dtype=dtype, keepdim=True)

        x = torch.full((7, 11), 2**30, dtype=torch.int32, device=device)
        compiled = torch.compile(fn, fullgraph=True)
        for repeat in (0, 1, 7, 17):
            ref = torch.empty(repeat, device=device)
            if repeat > 1:
                torch._dynamo.mark_dynamic(ref, 0, min=2, max=64)
            actual = compiled(x, ref)
            expected = fn(x, ref)
            self.assertEqual(actual, expected)
            self.assertEqual(actual.stride(), expected.stride())
            self.assertEqual(actual.dtype, dtype or torch.int64)
            self.assertFalse(torch._C._is_alias_of(actual, x))


class TestBroadcastVarianceFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["variance", "varying", "var_mean"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_dynamic_variance(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, ref):
            row = x.sum(-1)
            if kind == "varying":
                expanded = row.unsqueeze(-1) + ref
            else:
                expanded = row.unsqueeze(-1).expand(-1, -1, ref.size(0))
            if kind == "var_mean":
                variance, mean = torch.var_mean(expanded, dim=-1, correction=0)
                return (row + variance).sin(), mean
            return ((row + expanded.var(-1, correction=0)).sin(),)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for shape, repeat in (((17, 31, 24), 13), ((23, 37, 32), 19)):
            x = torch.randn(shape, device=device, requires_grad=training)
            ref = torch.randn(repeat, device=device)
            for tensor in (x, ref):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, ref)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    1 + int(training) + int(kind != "variance"),
                )
            else:
                actual = compiled(x, ref)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, ref)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weight = tuple(torch.randn_like(out) for out in expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("correction", [0, 1])
    @config.patch(force_disable_caches=True)
    def test_offset_leading_axis_special_values(self, device, correction):
        def fn(x, ref):
            sliced = x[:, 1:]
            expanded = sliced.unsqueeze(0).expand(ref.size(0), -1, -1)
            return expanded.var(0, correction=correction, keepdim=True)

        x = torch.tensor(
            [1.0, -0.0, 0.0, 1e38, -1e38, float("inf"), float("-inf"), float("nan")],
            device=device,
        ).repeat(3, 1)
        compiled = torch.compile(fn, fullgraph=True)
        for repeat in (13, 19, 1, 0):
            ref = torch.empty(repeat, device=device)
            if repeat > 1:
                torch._dynamo.mark_dynamic(ref, 0)
            actual = compiled(x, ref)
            expected = fn(x, ref)
            self.assertEqual(actual, expected, atol=0, rtol=0, equal_nan=True)
            self.assertEqual(actual[..., :4].signbit(), expected[..., :4].signbit())
            self.assertEqual(actual.stride(), expected.stride())
            self.assertFalse(torch._C._is_alias_of(actual, x))


class TestLastIntegerScanFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["last", "negative", "penultimate", "full"])
    @config.patch(force_disable_caches=True)
    def test_final_int32_prefix(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, marker):
            torch._check(x.size(-1) == marker.size(0))
            scan = (x * 3).cumsum(-1, dtype=torch.int32)
            index = -1 if kind == "negative" else marker.size(0) - 1
            if kind == "penultimate":
                index -= 1
            final = scan.select(-1, index) + 3
            return (final, scan) if kind == "full" else (final,)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for rows, cols, width in ((7, 11, 19), (9, 13, 1025)):
            x = torch.randint(
                -(2**31), 2**31, (rows, cols, width), dtype=torch.int32, device=device
            )
            x[0, 0, :4] = torch.tensor(
                [2**31 - 1, 1, -(2**31), -1], dtype=torch.int32, device=device
            )
            marker = torch.empty(width, device=device)
            for tensor in (x, marker):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, marker)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    1 if kind in ("last", "negative") else 2,
                )
            else:
                actual = compiled(x, marker)
            expected = fn(x, marker)
            self.assertEqual(actual, expected)
            if kind != "penultimate":
                wide = x.to(torch.int64).sum(-1) * 3 + 3
                self.assertEqual(actual[0], wide.to(torch.int32))

    @config.patch(force_disable_caches=True)
    def test_escaped_final_prefix_and_empty_axis(self, device):
        def fn(x):
            return x.cumsum(-1, dtype=torch.int32).select(-1, -1)

        compiled = torch.compile(fn, fullgraph=True)
        for width in (19, 1):
            x = torch.ones(7, 11, width, dtype=torch.int32, device=device)
            if width > 1:
                torch._dynamo.mark_dynamic(x, 2)
            actual, expected = compiled(x), fn(x)
            self.assertEqual(actual, expected)
            self.assertEqual(actual.stride(), expected.stride())
            self.assertEqual(actual.storage_offset(), expected.storage_offset())
        with self.assertRaises((IndexError, RuntimeError)):
            compiled(torch.empty(7, 11, 0, dtype=torch.int32, device=device))


class TestBroadcastCummaxFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["tail", "tail_pair", "varying"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_dynamic_broadcast_scan(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, shape):
            row = x.sum(-1).unsqueeze(-1)
            scan_input = (
                row + shape if kind == "varying" else row.expand(-1, -1, shape.size(0))
            )
            values, indices = scan_input.cummax(-1)
            tail = values.select(-1, -1).sin()
            return (tail,) if kind == "tail" else (tail, indices.select(-1, -1))

        expected_kernels = (
            5 + int(kind == "varying")
            if training
            else {"tail": 1, "tail_pair": 2, "varying": 3}[kind]
        )
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for rows, cols, width, repeat in ((17, 31, 24, 13), (23, 37, 32, 19)):
            x = torch.randn(rows, cols, width, device=device, requires_grad=training)
            shape = torch.randn(repeat, device=device)
            for tensor in (x, shape):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, shape)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    expected_kernels,
                )
            else:
                actual = compiled(x, shape)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, shape)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weights = torch.randn_like(expected[0])
                self.assertEqual(
                    torch.autograd.grad(actual[0], x, weights),
                    torch.autograd.grad(expected[0], x, weights),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("axis", [-1, 2])
    @config.patch(force_disable_caches=True)
    def test_full_prefix_values_and_tie_indices(self, device, axis):
        def fn(x, ref):
            expanded = x[:, 1:].unsqueeze(-1).expand(-1, -1, ref.size(0))
            return expanded.cummax(axis)

        x = (
            torch.tensor(
                [1.0, -0.0, 0.0, float("nan"), float("inf"), float("-inf"), 1e38],
                device=device,
            )
            .unsqueeze(-1)
            .repeat(1, 5)
            .T
        )
        compiled = torch.compile(fn, fullgraph=True)
        for repeat in (13, 19, 1, 0):
            ref = torch.empty(repeat, device=device)
            if repeat > 1:
                torch._dynamo.mark_dynamic(ref, 0)
            actual, expected = compiled(x, ref), fn(x, ref)
            self.assertEqual(actual, expected, equal_nan=True)
            values, indices = actual
            self.assertEqual(values[:, :2].signbit(), expected[0][:, :2].signbit())
            self.assertEqual(values.stride(), expected[0].stride())
            self.assertEqual(indices.stride(), expected[1].stride())
            self.assertEqual(
                indices, torch.arange(repeat, device=device).expand_as(indices)
            )
            self.assertFalse(torch._C._is_alias_of(values, x))
            self.assertFalse(torch._C._is_alias_of(values, indices))


class TestIntegerScanDifferencesFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["exact", "nonzero", "retained"])
    @config.patch(force_disable_caches=True)
    def test_cancellation(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x):
            prefix = torch.cumsum(x * 3, -1, dtype=torch.int32)
            shape = (*prefix.shape[:-1], 1)
            if kind == "nonzero":
                leading = torch.ones(shape, device=x.device, dtype=torch.int32)
            else:
                leading = torch.zeros(shape, device=x.device, dtype=torch.int32)
            result = torch.diff(prefix, dim=-1, prepend=leading) + 7
            return (prefix, result) if kind == "retained" else (result,)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for shape in ((7, 11, 19), (9, 13, 1025)):
            x = torch.randint(-(2**31), 2**31, shape, dtype=torch.int32, device=device)
            for dim in range(x.ndim):
                torch._dynamo.mark_dynamic(x, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    1 if kind == "exact" else 2,
                )
            else:
                actual = compiled(x)
            self.assertEqual(actual, fn(x))
            if kind == "exact":
                self.assertEqual(actual[0], (x.to(torch.int64) * 3 + 7).to(torch.int32))

    @config.patch(force_disable_caches=True)
    def test_escaping_result_keeps_contiguous_layout_and_fresh_storage(self, device):
        def fn(x):
            prefix = torch.cumsum(x, -1, dtype=torch.int32)
            zero = torch.zeros(
                (*prefix.shape[:-1], 1), device=x.device, dtype=torch.int32
            )
            return torch.diff(prefix, dim=-1, prepend=zero)

        x = torch.arange(7 * 11 * 19, device=device, dtype=torch.int32).reshape(
            11, 7, 19
        )
        x = x.transpose(0, 1)
        torch._dynamo.mark_dynamic(x, 2)
        actual = torch.compile(fn, fullgraph=True)(x)
        expected = fn(x)
        self.assertEqual(actual, expected)
        self.assertEqual(actual.stride(), expected.stride())
        self.assertFalse(torch._C._is_alias_of(actual, x))

    @config.patch(force_disable_caches=True)
    def test_zero_prepend_out_preserves_input_write(self, device):
        def fn(x, buffer):
            prefix = torch.cumsum(x, -1, dtype=torch.int32)
            leading = torch.zeros((2, 3, 1), out=buffer)
            return torch.diff(prefix, dim=-1, prepend=leading)

        x = torch.arange(2 * 3 * 19, device=device, dtype=torch.int32).reshape(2, 3, 19)
        torch._dynamo.mark_dynamic(x, 2)
        buffer = torch.full((2, 3, 1), 9, dtype=torch.int32, device=device)
        actual = torch.compile(fn, fullgraph=True)(x, buffer)
        self.assertEqual(actual, x)
        self.assertEqual(buffer, torch.zeros_like(buffer))


class TestFullIntegerTopkSumFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "kind",
        ["full", "twice", "partial", "indices", "values", "other_axis", "unbounded"],
    )
    @config.patch(force_disable_caches=True)
    def test_removes_only_private_full_axis_topk(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, ref):
            k = ref.size(0) * (2 if kind == "twice" else 1)
            if kind == "partial":
                torch._check(k < x.size(1))
            else:
                torch._check(k == x.size(1))
            if kind != "unbounded":
                torch._check(x.size(1) <= 4096)
            values, indices = torch.topk(x.bitwise_xor(17), k, dim=-1)
            axis = 0 if kind == "other_axis" else -1
            summed = values.sum(axis, dtype=torch.int64).bitwise_xor(31)
            if kind == "indices":
                return summed, indices
            if kind == "values":
                return summed, values
            return (summed,)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        optimized = kind in ("full", "twice")
        for rows, width in ((7, 34), (9, 46), (11, 54)):
            x = torch.randint(
                -(2**31), 2**31, (rows, width), dtype=torch.int32, device=device
            )
            if kind != "indices":
                x[0].fill_(torch.iinfo(torch.int32).max)
                x[1].fill_(torch.iinfo(torch.int32).min)
            ref = torch.empty(
                width // 2 if kind in ("twice", "partial") else width, device=device
            )
            for tensor in (x, ref):
                for dim in range(tensor.ndim):
                    torch._dynamo.maybe_mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, ref)
                self.assertEqual(
                    sum(code.count("torch.ops.aten.topk.default(") for code in codes),
                    int(not optimized),
                )
                self.assertEqual(
                    sum(
                        line.lstrip()
                        .partition("(")[0]
                        .removeprefix("generated_kernel_")
                        .isdigit()
                        for code in codes
                        for line in code.splitlines()
                    ),
                    1 if optimized else 2,
                )
            else:
                actual = compiled(x, ref)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, ref)
            self.assertEqual(actual, expected)
            self.assertEqual(actual[0].stride(), expected[0].stride())
        if kind == "full":
            with self.assertRaises(RuntimeError):
                compiled(x, ref[: ref.size(0) // 2])


class TestPixelRoundTripFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["matching", "different", "reverse"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_round_trip_epilogue(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x):
            row = x.sum(-1)
            if kind == "matching":
                torch._check(x.size(1) >= 8)
                torch._check(x.size(1) % 4 == 0)
                return torch.pixel_unshuffle(torch.pixel_shuffle(row, 2), 2).sin()
            factor = 4 if kind == "different" else 2
            return torch.pixel_shuffle(torch.pixel_unshuffle(row, 2), factor).sin()

        expected_kernels = (
            (2 if training else 1) if kind == "matching" else (5 if training else 2)
        )
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for shape in ((3, 12, 14, 16, 19), (5, 20, 18, 22, 23)):
            x = torch.randn(shape, device=device, requires_grad=training)
            for dim in range(x.ndim):
                torch._dynamo.mark_dynamic(x, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    expected_kernels,
                )
            else:
                actual = compiled(x)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual.stride(), expected.stride())
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("mutate", [False, True])
    @config.patch(force_disable_caches=True)
    def test_independent_storage_and_snapshot(self, device, mutate):
        def fn(x):
            torch._check(x.size(1) >= 8)
            torch._check(x.size(1) % 4 == 0)
            row = x.sum(-1)
            shuffled = torch.pixel_shuffle(row, 2)
            if mutate:
                row.add_(1)
            return row, torch.pixel_unshuffle(shuffled, 2)

        x = torch.randn(3, 12, 14, 16, 19, device=device)
        torch._dynamo.mark_dynamic(x, 1)
        compiled = torch.compile(fn, fullgraph=True)
        actual, expected = compiled(x), fn(x)
        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        self.assertEqual(actual[1].stride(), expected[1].stride())
        self.assertFalse(torch._C._is_alias_of(*actual))
        with self.assertRaises(RuntimeError):
            compiled(torch.randn(3, 13, 14, 16, 19, device=device))


class TestConstantIotaMaskFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["lt", "ge", "partial"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_shape_proven_branch(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, y, marker):
            width, bound = x.size(1), marker.size(0)
            if kind != "partial":
                torch._check(width <= bound)
            ramp = torch.arange(width, device=x.device)
            lhs, rhs = x.sum(-1), y.amax(-1)
            if kind == "ge":
                return torch.where(ramp >= bound, rhs, lhs).sin()
            return torch.where(ramp < bound, lhs, rhs).sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        for rows, cols, rx, ry in ((7, 11, 31, 17), (9, 13, 27, 19)):
            x = torch.randn(rows, cols, rx, device=device, requires_grad=training)
            y = torch.randn(rows, cols, ry, device=device, requires_grad=training)
            marker = torch.empty(cols + (-3 if kind == "partial" else 5), device=device)
            for tensor in (x, y, marker):
                for dim in range(tensor.ndim):
                    torch._dynamo.maybe_mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, y, marker)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    4 if training else (2 if kind == "partial" else 1),
                )
            else:
                actual = compiled(x, y, marker)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, y, marker)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, (x, y), weight),
                    torch.autograd.grad(expected, (x, y), weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("promote", [False, True])
    @config.patch(force_disable_caches=True)
    def test_fresh_storage_and_dtype(self, device, promote):
        def fn(x, y, marker):
            width, bound = x.size(1), marker.size(0)
            torch._check(width <= bound)
            ramp = torch.arange(width, device=x.device)
            return x, torch.where(ramp < bound, x, y)

        x = (
            torch.randint(-128, 127, (7, 11), dtype=torch.int32, device=device)
            if promote
            else torch.randn(7, 11, device=device)
        )
        y = torch.randn(7, 11, device=device)
        marker = torch.empty(19, device=device)
        for tensor in (x, y, marker):
            for dim in range(tensor.ndim):
                torch._dynamo.maybe_mark_dynamic(tensor, dim)
        compiled = torch.compile(fn, fullgraph=True, dynamic=True)
        actual, expected = compiled(x, y, marker), fn(x, y, marker)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[1].stride(), expected[1].stride())
        self.assertFalse(torch._C._is_alias_of(*actual))
        with self.assertRaises(RuntimeError):
            compiled(x, y, marker[:8])


class TestCompleteMaskedScatterFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("partial", [False, True])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_coverage_and_gradients(self, device, partial, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, base, ref):
            src = x.sum(-1)
            torch._check(base.size(0) == src.size(0))
            torch._check(base.size(1) == src.size(1))
            width, cap = src.size(1), ref.size(0)
            if not partial:
                torch._check(width <= cap)
                torch._check(width <= 128)
            mask = (torch.arange(width, device=x.device) < cap).unsqueeze(0)
            return base.masked_scatter(mask.expand_as(base), src).sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for rows, cols, depth, cap in ((17, 31, 24, 47), (23, 37, 32, 53)):
            x = torch.randn(rows, cols, depth, device=device, requires_grad=training)
            base = torch.randn(rows, cols, device=device, requires_grad=training)
            ref = torch.empty(cols - 5 if partial else cap, device=device)
            for tensor in (x, base, ref):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, base, ref)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    4 if training else (3 if partial else 1),
                )
            else:
                actual = compiled(x, base, ref)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, base, ref)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weight = torch.randn_like(expected)
                gradients = torch.autograd.grad(actual, (x, base), weight)
                self.assertEqual(
                    gradients,
                    torch.autograd.grad(expected, (x, base), weight),
                    atol=2e-4,
                    rtol=2e-4,
                )
                if not partial:
                    self.assertEqual(gradients[1], torch.zeros_like(base))

    @config.patch(force_disable_caches=True)
    def test_preserves_fresh_storage_and_invalid_source(self, device):
        def fn(src, base, ref):
            torch._check(base.size(1) <= ref.size(0))
            cols = torch.arange(base.size(1), device=base.device)
            mask = (cols < ref.size(0)).unsqueeze(0).expand_as(base)
            return base.masked_scatter(mask, src)

        storage = torch.randn(9, 11, device=device)
        storage[1, 0] = -0.0
        src, base = storage[1:8], storage[2:9]
        ref = torch.empty(19, device=device)
        for tensor in (src, base, ref):
            for dim in range(tensor.ndim):
                torch._dynamo.mark_dynamic(tensor, dim)
        compiled = torch.compile(fn, fullgraph=True)
        actual, expected = compiled(src, base, ref), fn(src, base, ref)
        self.assertEqual(actual, expected)
        self.assertTrue(actual[0, 0].signbit().item())
        self.assertEqual(actual.stride(), expected.stride())
        self.assertFalse(torch._C._is_alias_of(actual, src))
        self.assertFalse(torch._C._is_alias_of(actual, base))
        for run in (fn, compiled):
            with self.assertRaises(RuntimeError):
                run(src[:-1], base, ref)


class TestCompleteNonzeroRangeFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("partial", [False, True])
    @parametrize("training", [False, True])
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    @config.patch(force_disable_caches=True)
    def test_indexed_reduction(self, device, partial, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, ref):
            width, cap = x.size(1), ref.size(0)
            if not partial:
                torch._check(width <= 128)
                torch._check(width <= cap)
            ramp = torch.arange(width, device=x.device)
            indices = torch.nonzero(ramp < cap).flatten()
            torch._check(indices.numel() == (cap if partial else width))
            return x.sum(-1).index_select(1, indices).sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for rows, cols, depth, cap in ((17, 31, 24, 41), (23, 37, 32, 53)):
            x = torch.randn(rows, cols, depth, device=device, requires_grad=training)
            ref = torch.empty(cols - 7 if partial else cap, device=device)
            for tensor in (x, ref):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, ref)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    5 if training else (3 if partial else 1),
                )
            else:
                actual = compiled(x, ref)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, ref)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("kind", ["flattened", "raw", "unbacked"])
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    @config.patch(force_disable_caches=True)
    def test_coordinate_storage_and_shape(self, device, kind):
        def fn(x, ref):
            width, cap = x.size(0), ref.size(0)
            torch._check(width <= cap)
            ramp = torch.arange(width, device=x.device)
            coordinates = torch.nonzero(ramp < cap)
            if kind != "unbacked":
                torch._check(coordinates.size(0) == width)
            result = coordinates if kind == "raw" else coordinates.flatten()
            return ramp, result, result.size(0)

        x, ref = torch.empty(31, device=device), torch.empty(41, device=device)
        for t in (x, ref):
            torch._dynamo.mark_dynamic(t, 0)
        compiled = torch.compile(fn, fullgraph=True)
        actual, expected = compiled(x, ref), fn(x, ref)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[1].stride(), expected[1].stride())
        self.assertFalse(torch._C._is_alias_of(actual[0], actual[1]))
        with self.assertRaises(RuntimeError):
            compiled(x, ref[:17])


class TestCompleteOnehotCountsFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["complete", "partial", "shifted"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_onehot_counts_epilogue(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, ref):
            width, count = x.size(1), ref.size(0)
            if kind != "partial":
                torch._check(width >= 8)
                torch._check(width <= count)
                torch._check(count <= 128)
            labels = torch.arange(width, device=x.device)
            start = int(kind == "shifted")
            classes = torch.arange(start, count + start, device=x.device)
            histogram = (labels[:, None] == classes[None, :]).sum(-1)
            return (x.sum(-1) + histogram).sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for rows, cols, k, count in ((17, 31, 24, 47), (23, 37, 32, 53)):
            x = torch.randn(rows, cols, k, device=device, requires_grad=training)
            ref = torch.empty(cols - 5 if kind == "partial" else count, device=device)
            for tensor in (x, ref):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, ref)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    1 + int(training) + int(kind != "complete"),
                )
            else:
                actual = compiled(x, ref)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, ref)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weights = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weights),
                    torch.autograd.grad(expected, x, weights),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @config.patch(force_disable_caches=True)
    def test_counts_have_independent_storage(self, device):
        def fn(x, ref):
            torch._check(x.size(0) <= ref.size(0))
            labels = torch.arange(x.size(0), device=x.device)
            classes = torch.arange(ref.size(0), device=x.device)
            return labels, (labels[:, None] == classes[None, :]).sum(-1)

        compiled = torch.compile(fn, fullgraph=True)
        for width in (17, 1, 0):
            x, ref = torch.empty(width, device=device), torch.empty(29, device=device)
            if width > 1:
                torch._dynamo.mark_dynamic(x, 0)
                torch._dynamo.mark_dynamic(ref, 0)
            actual, expected = compiled(x, ref), fn(x, ref)
            self.assertEqual(actual, expected)
            self.assertEqual(actual[1].stride(), expected[1].stride())
            self.assertFalse(torch._C._is_alias_of(*actual))
            actual[0].fill_(42)
            self.assertEqual(actual[1], expected[1])


class TestCompleteBincountRangeFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["complete", "repeated", "larger"])
    @parametrize("training", [False, True])
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    @config.patch(force_disable_caches=True)
    def test_histogram_epilogue(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x):
            width = x.size(1)
            torch._check(width <= 128)
            labels = torch.arange(width, device=x.device)
            if kind == "repeated":
                labels = labels % 3
            minimum = width + 3 if kind == "larger" else width
            counts = torch.bincount(labels, minlength=minimum)
            torch._check(counts.size(0) == minimum)
            if kind == "larger":
                counts = counts[:width]
            return (x.sum(-1) + counts).sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for shape in ((17, 31, 24), (23, 37, 32)):
            x = torch.randn(shape, device=device, requires_grad=training)
            for dim in range(x.ndim):
                torch._dynamo.mark_dynamic(x, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    1 + int(training) + int(kind != "complete"),
                )
            else:
                actual = compiled(x)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("kind", ["unweighted", "weighted", "unbacked"])
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    @config.patch(force_disable_caches=True)
    def test_fresh_counts_with_observed_size(self, device, kind):
        def fn(x):
            width = x.size(0)
            torch._check(width <= 128)
            labels = torch.arange(width, device=x.device)
            weights = x if kind == "weighted" else None
            counts = torch.bincount(labels, weights=weights, minlength=width)
            if kind != "unbacked":
                torch._check(counts.size(0) == width)
            return labels, counts, counts.size(0)

        compiled = torch.compile(fn, fullgraph=True)
        for width in (17,) if kind == "weighted" else (17, 1, 0):
            x = torch.randn(width, device=device)
            if width > 1:
                torch._dynamo.mark_dynamic(x, 0)
            actual, expected = compiled(x), fn(x)
            self.assertEqual(actual, expected)
            self.assertEqual(actual[1].stride(), expected[1].stride())
            self.assertFalse(torch._C._is_alias_of(actual[0], actual[1]))
            actual[0].fill_(-7)
            self.assertEqual(actual[1], expected[1])


class TestCoveredRangeSearchFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["covered", "shorter", "right"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_range_search(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, ref):
            n, c = x.size(1), ref.size(0)
            if kind != "shorter":
                torch._check(n <= c)
                torch._check(c <= 128)
            v = torch.arange(n, device=x.device, dtype=torch.int32)
            b = torch.arange(c, device=x.device, dtype=torch.int32)
            result = (
                torch.searchsorted(b, v, right=True)
                if kind == "right"
                else torch.searchsorted(b, v)
            )
            return (x.sum(-1) + result).sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for rows, cols, depth, cap in ((17, 31, 24, 47), (23, 37, 32, 53)):
            x = torch.randn(rows, cols, depth, device=device, requires_grad=training)
            ref = torch.empty(cols - 5 if kind == "shorter" else cap, device=device)
            for tensor in (x, ref):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, ref)
                self.assertEqual(
                    sum(
                        code.count("torch.ops.aten.searchsorted.Tensor(")
                        for code in codes
                    ),
                    int(kind != "covered"),
                )
                self.assertEqual(
                    sum(
                        line.lstrip()
                        .partition("(")[0]
                        .removeprefix("generated_kernel_")
                        .isdigit()
                        for code in codes
                        for line in code.splitlines()
                    ),
                    (1 if kind == "covered" else 3) + int(training),
                )
            else:
                actual = compiled(x, ref)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, ref)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )
        if kind == "covered":
            with self.assertRaises(RuntimeError):
                compiled(x, ref[:17])


class TestKnownSortedRampFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["values", "indices", "descending", "modulo"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_single_projection(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x):
            width = x.size(1)
            torch._check(width <= 128)
            ramp = torch.arange(width, dtype=torch.int32, device=x.device)
            if kind == "modulo":
                ramp = ramp % 7
            pair = (
                torch.sort(ramp, descending=True)
                if kind == "descending"
                else torch.sort(ramp)
            )
            value = pair.indices if kind == "indices" else pair.values
            return (x.sum(-1) + value).sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for shape in ((17, 31, 24), (23, 37, 32)):
            x = torch.randn(shape, device=device, requires_grad=training)
            for dim in range(x.ndim):
                torch._dynamo.mark_dynamic(x, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    1 + int(training) + int(kind in ("descending", "modulo")),
                )
            else:
                actual = compiled(x)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weights = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weights),
                    torch.autograd.grad(expected, x, weights),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("both", [False, True])
    @config.patch(force_disable_caches=True)
    def test_returned_values_do_not_alias_ramp(self, device, both):
        def fn(x):
            width = x.size(0)
            torch._check(width <= 128)
            ramp = torch.arange(width, dtype=torch.int32, device=x.device)
            sorted_ = torch.sort(ramp)
            return (
                (ramp, sorted_.values, sorted_.indices)
                if both
                else (ramp, sorted_.values)
            )

        compiled = torch.compile(fn, fullgraph=True)
        for width in (31, 1, 0):
            x = torch.empty(width, device=device)
            if width > 1:
                torch._dynamo.mark_dynamic(x, 0)
            actual, expected = compiled(x), fn(x)
            self.assertEqual(actual, expected)
            for out, eager_out in zip(actual, expected, strict=True):
                self.assertEqual(out.stride(), eager_out.stride())
            self.assertFalse(torch._C._is_alias_of(actual[0], actual[1]))
            actual[0].fill_(-7)
            self.assertEqual(actual[1], expected[1])


class TestSingletonEmbeddingBagFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "kind,training",
        [
            ("single", False),
            ("single", True),
            ("pairs", False),
            ("reverse", False),
        ],
    )
    @config.patch(force_disable_caches=True)
    def test_dynamic_singleton_bags(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x):
            weight = x.sum(-1)
            rows, features = weight.shape
            torch._check(rows <= 128)
            torch._check(features <= 1024)
            indices = torch.arange(rows, device=x.device)
            if kind == "reverse":
                indices = torch.arange(rows - 1, -1, -1, device=x.device)
            offsets = torch.arange(
                0, rows, 2 if kind == "pairs" else 1, device=x.device
            )
            return F.embedding_bag(indices, weight, offsets, mode="sum").sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for shape in ((17, 31, 24), (23, 37, 32)):
            x = torch.randn(shape, device=device, requires_grad=training)
            for dim in range(x.ndim):
                torch._dynamo.mark_dynamic(x, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x)
                self.assertEqual(
                    sum(
                        line.lstrip()
                        .partition("(")[0]
                        .removeprefix("generated_kernel_")
                        .isdigit()
                        for code in codes
                        for line in code.splitlines()
                    ),
                    2 if kind == "single" and not training else 4,
                )
                if not training:
                    self.assertEqual(
                        sum(
                            code.count(
                                "torch.ops.aten._embedding_bag_forward_only.default("
                            )
                            for code in codes
                        ),
                        int(kind != "single"),
                    )
            else:
                actual = compiled(x)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weights = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weights),
                    torch.autograd.grad(expected, x, weights),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("kind", ["single", "weighted", "padding", "last_offset", "auxiliary"])
    @config.patch(force_disable_caches=True)
    def test_fresh_storage_and_nondefault_bags(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal embedding-bag semantics")

        def fn(x):
            torch._check(x.size(0) <= 128)
            torch._check(x.size(1) <= 1024)
            ramp = torch.arange(x.size(0), device=x.device)
            if kind == "weighted":
                weights = torch.full((x.size(0),), 2.0, device=x.device)
                return (
                    F.embedding_bag(
                        ramp, x, ramp, mode="sum", per_sample_weights=weights
                    ),
                )
            if kind == "padding":
                return (F.embedding_bag(ramp, x, ramp, mode="sum", padding_idx=0),)
            if kind == "last_offset":
                return (
                    F.embedding_bag(
                        ramp, x, ramp, mode="sum", include_last_offset=True
                    ),
                )
            if kind == "auxiliary":
                value, offsets, _, _ = torch.ops.aten._embedding_bag_forward_only(
                    x, ramp, ramp
                )
                return value, offsets
            return (F.embedding_bag(ramp, x, ramp, mode="sum"),)

        # Offset and strided input with a distinct, compact output.
        x = torch.randn(19, 62, device=device)[1:18, ::2]
        x[0, :5] = torch.tensor(
            [-0.0, 0.0, float("inf"), float("-inf"), float("nan")], device=device
        )
        for dim in range(x.ndim):
            torch._dynamo.maybe_mark_dynamic(x, dim)
        actual = torch.compile(fn, fullgraph=True)(x)
        expected = fn(x)
        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4, equal_nan=True)
        self.assertEqual(actual[0].stride(), expected[0].stride())
        self.assertEqual(actual[0][0, :2].signbit(), expected[0][0, :2].signbit())
        self.assertFalse(torch._C._is_alias_of(actual[0], x))

    @config.patch(force_disable_caches=True)
    def test_native_stride_overflow_still_raises(self, device):
        if torch.device(device).type != "mps":
            self.skipTest("Metal uses uint32 embedding-bag strides")

        from torch._inductor.fx_passes.post_grad import (
            _embedding_bag_has_one_row_per_bag,
        )

        graph = torch.fx.Graph()
        weight = graph.placeholder("weight")
        weight.meta["val"] = torch.empty(3, device=device).as_strided(
            (1, 3), (2**32, 1)
        )
        ramp = graph.call_function(
            torch.ops.prims.iota.default, (1,), {"start": 0, "step": 1}
        )
        ramp.meta["val"] = torch.arange(1, device=device)
        output = graph.call_function(torch.ops.aten.clone.default, (weight,))
        output.meta["val"] = torch.empty((1, 3), device=device)
        match = SimpleNamespace(
            kwargs={"weight": weight, "indices": ramp, "offsets": ramp},
            output_node=lambda: output,
        )
        with self.assertRaisesRegex(RuntimeError, "uint32_t"):
            torch.ops.aten._embedding_bag_forward_only(
                weight.meta["val"], ramp.meta["val"], ramp.meta["val"]
            )
        self.assertFalse(_embedding_bag_has_one_row_per_bag(match))


class TestIntegerIdentityMatmulFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["square", "rectangular", "flipped", "float"])
    @config.patch(force_disable_caches=True)
    def test_identity_epilogue(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal integer matrix multiplication")

        def fn(x, ref):
            rows, width = x.shape
            torch._check(rows <= 4096)
            torch._check(width <= 4096)
            extent = ref.size(0) * (1 if kind == "rectangular" else 2)
            if kind != "rectangular":
                torch._check(extent == width)
            eye = torch.eye(width, extent, dtype=x.dtype, device=x.device)
            if kind == "flipped":
                eye = eye.flip(0)
            if kind == "float":
                return torch.mm(x.cos(), eye).sin()
            return torch.mm(x.bitwise_xor(17), eye).bitwise_xor(31)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        for rows, width in ((7, 34), (9, 46)):
            if kind == "float":
                x = torch.randn(rows, width, device=device, requires_grad=True)
            else:
                x = torch.randint(
                    -(2**31), 2**31, (rows, width), dtype=torch.int32, device=device
                )
                x[0].fill_(torch.iinfo(torch.int32).min)
                x[1].fill_(torch.iinfo(torch.int32).max)
            ref = torch.empty(width // 2, device=device)
            for tensor in (x, ref):
                for dim in range(tensor.ndim):
                    torch._dynamo.maybe_mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, ref)
                mm_calls = sum(
                    code.count("torch.ops.aten.mm.default(")
                    + code.count("extern_kernels.mm(")
                    for code in codes
                )
                if kind == "float":
                    self.assertGreater(mm_calls, 0)
                else:
                    self.assertEqual(mm_calls, int(kind != "square"))
                    self.assertEqual(
                        sum(code.count("= async_compile.metal(") for code in codes),
                        1 if kind == "square" else 3,
                    )
            else:
                actual = compiled(x, ref)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, ref)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual.stride(), expected.stride())
            if kind == "float":
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )
        if kind == "square":
            with self.assertRaises(RuntimeError):
                compiled(x, ref[:-1])

    @parametrize("kind", ["contiguous", "transposed", "singleton"])
    @config.patch(force_disable_caches=True)
    def test_fresh_matmul_result(self, device, kind):
        def fn(x):
            rows, width = x.shape
            torch._check(rows <= 4096)
            torch._check(width <= 4096)
            return x, torch.mm(x, torch.eye(width, dtype=x.dtype, device=x.device))

        width = 1 if kind == "singleton" else 17
        x = torch.arange(7 * width, dtype=torch.int32, device=device)
        x = x.reshape(width, 7).T if kind == "transposed" else x.reshape(7, width)
        for dim in range(x.ndim):
            torch._dynamo.maybe_mark_dynamic(x, dim)
        actual = torch.compile(fn, fullgraph=True, dynamic=True)(x)
        expected = fn(x)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[1].stride(), expected[1].stride())
        self.assertFalse(torch._C._is_alias_of(*actual))
        want = expected[1].clone()
        actual[0].fill_(-7)
        self.assertEqual(actual[1], want)


class TestUnitContractionIntegerMatmul(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["single", "large", "multiple", "float"])
    @config.patch(force_disable_caches=True)
    def test_pointwise_epilogue(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal integer matrix multiplication")

        def fn(x, y):
            return ((x * 3) @ y) + 5

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        shapes = ((129, 137), (143, 131)) if kind == "large" else ((17, 31), (23, 37))
        for rows, cols in shapes:
            k = 3 if kind == "multiple" else 1
            if kind == "float":
                x = torch.randn(rows, k, device=device, requires_grad=True)
                y = torch.randn(k, cols, device=device, requires_grad=True)
            else:
                x = torch.randint(
                    -(2**31), 2**31, (rows, k), dtype=torch.int32, device=device
                )
                y = torch.randint(
                    -(2**31), 2**31, (k, cols), dtype=torch.int32, device=device
                )
                x[0, 0] = -(2**31)
                y[0, 0] = -(2**31)
            limit = 256 if kind == "large" else 128
            torch._dynamo.mark_dynamic(x, 0, min=2, max=limit)
            torch._dynamo.mark_dynamic(y, 1, min=2, max=limit)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, y)
                calls = sum(
                    c.count("torch.ops.aten.mm.default(")
                    + c.count("extern_kernels.mm(")
                    for c in codes
                )
                if kind == "float":
                    self.assertGreater(calls, 0)
                else:
                    self.assertEqual(calls, int(kind != "single"))
                    self.assertEqual(
                        sum(c.count("= async_compile.metal(") for c in codes),
                        1 if kind == "single" else 2,
                    )
            else:
                actual = compiled(x, y)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, y)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if kind == "single":
                wide = (x * 3).to(torch.int64) * y.to(torch.int64)
                self.assertEqual(actual, wide.to(torch.int32) + 5)
            if kind == "float":
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, (x, y), weight),
                    torch.autograd.grad(expected, (x, y), weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("rows,cols", [(7, 11), (1, 11), (7, 1), (0, 11), (7, 0)])
    @config.patch(force_disable_caches=True)
    def test_raw_strided_product(self, device, rows, cols):
        if torch.device(device).type != "mps":
            self.skipTest("Metal integer matrix multiplication")

        def fn(x, y):
            product = x @ y
            return product, product.bitwise_xor(31)

        storage = torch.arange(
            2 * max(rows, cols) + 4, dtype=torch.int32, device=device
        )
        x = storage[1 : 1 + 2 * rows : 2].unsqueeze(1)
        y = storage[2 : 2 + 2 * cols : 2].unsqueeze(0)
        if rows > 1:
            torch._dynamo.mark_dynamic(x, 0, min=2, max=128)
        if cols > 1:
            torch._dynamo.mark_dynamic(y, 1, min=2, max=128)
        actual, expected = torch.compile(fn, fullgraph=True)(x, y), fn(x, y)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0].stride(), expected[0].stride())
        self.assertEqual(actual[0].storage_offset(), expected[0].storage_offset())
        self.assertFalse(torch._C._is_alias_of(actual[0], storage))
        self.assertFalse(torch._C._is_alias_of(*actual))


class TestSameSizeNearestFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["bounded", "unbounded", "downsample"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_resized_copy_and_reduction(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal nearest-resize regression")

        def fn(x, marker):
            source = x.sum(-1)
            if kind != "unbounded":
                torch._check(source.size(-1) <= 2048)
            if kind != "downsample":
                torch._check(source.size(-1) == marker.size(0))
            result = F.interpolate(source, size=marker.shape, mode="nearest")
            return source, result

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for shape in ((2, 3, 10, 32), (3, 5, 14, 24)):
            x = torch.randn(shape, device=device, requires_grad=training)
            marker = torch.empty(
                shape[2] - 2 if kind == "downsample" else shape[2], device=device
            )
            for tensor in (x, marker):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, marker)
                kernels = sum(code.count("= async_compile.metal(") for code in codes)
                if kind == "bounded":
                    self.assertEqual(kernels, 1 + int(training))
                elif not training:
                    self.assertEqual(kernels, 2)
            else:
                actual = compiled(x, marker)
            if kind == "bounded":
                self.assertEqual(counter.frame_count, 1)
            expected = fn(x, marker)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual[1].stride(), expected[1].stride())
            self.assertFalse(torch._C._is_alias_of(*actual))
            if training:
                weights = tuple(torch.randn_like(out) for out in expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weights),
                    torch.autograd.grad(expected, x, weights),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @config.patch(force_disable_caches=True)
    def test_offset_input_and_invalid_extent(self, device):
        def fn(x):
            torch._check(x.size(-1) <= 2048)
            return F.interpolate(x, size=x.shape[-1:], mode="nearest")

        x = torch.randn(2, 5, 42, device=device)[:, 1:, 1::2]
        torch._dynamo.mark_dynamic(x, 2)
        compiled = torch.compile(fn, fullgraph=True)
        actual, expected = compiled(x), fn(x)
        self.assertEqual(actual, expected)
        self.assertEqual(actual.stride(), expected.stride())
        self.assertFalse(torch._C._is_alias_of(actual, x))
        for evaluate in (fn, compiled):
            with self.assertRaises(RuntimeError):
                evaluate(x[..., :0])


class TestUnfoldWindowFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @config.patch(force_disable_caches=True, assert_indirect_indexing=True)
    def test_default_backward_emits_bounds_indices(self, device):
        if torch.device(device).type != "mps":
            self.skipTest("Metal bounds code generation")

        def fn(x, template):
            width = template.size(0)
            torch._check(x.size(-1) % width == 0)
            return x.softmax(-1).unfold(-1, width, width).sin()

        x = torch.randn(17, 96, device=device, requires_grad=True)
        template = torch.empty(8, device=device)
        for dim in range(x.ndim):
            torch._dynamo.mark_dynamic(x, dim)
        actual = torch.compile(fn, fullgraph=True)(x, template)
        expected = fn(x, template)
        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        weight = torch.randn_like(expected)
        self.assertEqual(
            torch.autograd.grad(actual, x, weight),
            torch.autograd.grad(expected, x, weight),
            atol=2e-4,
            rtol=2e-4,
        )

    @parametrize("kind", ["complete", "restored", "truncated", "overlap"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True, assert_indirect_indexing=True)
    def test_window_split_from_existing_divisibility(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal window kernel counts")

        def fn(x, template):
            width = template.size(0)
            if kind in ("complete", "restored"):
                torch._check(x.size(-1) % width == 0)
            step = width - 1 if kind == "overlap" else width
            view = x.softmax(-1).unfold(-1, width, step)
            if kind in ("restored", "truncated"):
                view = view.flatten(-2)
            return view.sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        template = torch.empty(8, device=device)
        for rows, width in ((17, 96), (23, 128)):
            x = torch.randn(
                rows,
                width + int(kind == "truncated"),
                device=device,
                requires_grad=training,
            )
            for dim in range(x.ndim):
                torch._dynamo.mark_dynamic(x, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, template)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    (1 if kind in ("complete", "restored") else 2) + 3 * int(training),
                )
            else:
                actual = compiled(x, template)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, template)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual.stride(), expected.stride())
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )


class TestLayerNormCropFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["crop", "normalized_axis", "shared", "view", "eps"])
    @config.patch(force_disable_caches=True)
    def test_preserves_layout_and_observed_norm(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal LayerNorm crop regression")

        def fn(x, marker):
            start, size = marker.shape
            extent = x.size(-1) if kind == "normalized_axis" else x.size(1)
            torch._check(start + size < extent)
            if kind == "eps":
                norm = F.layer_norm(x, (x.size(-1),), eps=1e-3)
            else:
                norm = F.layer_norm(x, (x.size(-1),))
            if kind == "normalized_axis":
                return (norm[..., start : start + size].sin(),)
            cut = norm[:, start : start + size, :]
            if kind == "view":
                return (cut,)
            return (norm, cut.sin()) if kind == "shared" else (cut.sin(),)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        expected_kernels = 1 if kind in ("crop", "view") else 2
        for shape, window in (((17, 79, 64), (11, 31)), ((23, 83, 96), (13, 37))):
            x, marker = (
                torch.randn(shape, device=device),
                torch.empty(window, device=device),
            )
            for tensor, bounds in (
                (x, ((16, 24), (70, 100), (64, 128))),
                (marker, ((10, 18), (20, 44))),
            ):
                for dim, (lo, hi) in enumerate(bounds):
                    torch._dynamo.mark_dynamic(tensor, dim, min=lo, max=hi)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, marker)
                self.assertEqual(
                    sum(c.count("= async_compile.metal(") for c in codes),
                    expected_kernels,
                )
            else:
                actual = compiled(x, marker)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, marker)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            for got, want in zip(actual, expected, strict=True):
                self.assertEqual(got.stride(), want.stride())

    @config.patch(force_disable_caches=True)
    def test_nonfinite_discarded_rows_keep_original_backward(self, device):
        if torch.device(device).type != "mps":
            self.skipTest("Metal LayerNorm crop regression")

        def fn(x, marker):
            start, size = marker.shape
            torch._check(start + size < x.size(1))
            return F.layer_norm(x, (x.size(-1),))[:, start : start + size, :].sin()

        x = torch.randn(17, 79, 64, device=device)
        x[0, 0, 0] = float("nan")
        x[1, 0, 0] = float("inf")
        x.requires_grad_()
        marker = torch.empty(11, 31, device=device)
        for tensor in (x, marker):
            for dim in range(tensor.ndim):
                torch._dynamo.mark_dynamic(tensor, dim)
        actual, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, marker)
        self.assertEqual(sum(c.count("= async_compile.metal(") for c in codes), 3)
        expected = fn(x, marker)
        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        weight = torch.randn_like(expected)
        (actual_grad,) = torch.autograd.grad(actual, x, weight)
        (expected_grad,) = torch.autograd.grad(expected, x, weight)
        self.assertEqual(
            actual_grad, expected_grad, atol=2e-4, rtol=2e-4, equal_nan=True
        )
        self.assertTrue(expected_grad[:2, 0, :].isnan().all().item())


class TestNestedIntegerExtremaFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "kind",
        ["exact", "permuted", "shared", "float", "strided", "inferred", "unbounded"],
    )
    @config.patch(force_disable_caches=True)
    def test_row_groups(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal nested extrema regression")

        def fn(x, target):
            rows = x.amax(-1)
            ordered = rows.T if kind == "permuted" else rows
            shape = (target.size(0), -1) if kind == "inferred" else target.shape
            out = ordered.flatten()[1:].reshape(shape).amax(-1)
            return (rows, out) if kind == "shared" else (out,)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for source, group in (((6, 11, 32), (5, 13)), ((7, 8, 48), (5, 11))):
            if kind == "float":
                x = torch.full(source, -0.0, dtype=torch.float32, device=device)
                x[0, 1, 0] = 0.0
            else:
                width = source[-1] * (2 if kind == "strided" else 1)
                x = torch.randint(
                    -(2**31),
                    2**31,
                    (*source[:-1], width),
                    dtype=torch.int32,
                    device=device,
                )
                if kind == "strided":
                    x = x[..., 1::2]
                flat = x.reshape(-1, source[-1])
                flat[1 : group[1] + 1] = torch.iinfo(torch.int32).min
                flat[-1, -1] = torch.iinfo(torch.int32).max
            marker = torch.empty(group, device=device)
            for tensor in (x, marker):
                for dim in range(tensor.ndim):
                    bounds = {} if kind == "unbounded" else {"min": 2, "max": 256}
                    torch._dynamo.mark_dynamic(tensor, dim, **bounds)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, marker)
                self.assertEqual(
                    sum(c.count("= async_compile.metal(") for c in codes),
                    1 if kind == "exact" else 2,
                )
            else:
                actual = compiled(x, marker)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x, marker)
            self.assertEqual(actual, expected)
            self.assertEqual(actual[-1].stride(), expected[-1].stride())
            if kind == "float":
                self.assertEqual(actual[-1].signbit(), expected[-1].signbit())
            if kind in ("exact", "strided"):
                self.assertEqual(actual[0][0].item(), torch.iinfo(torch.int32).min)


class TestCompleteImageTilesFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "kind,training",
        [
            ("complete", False),
            ("complete", True),
            ("dynamic", False),
            ("dynamic", True),
            ("overlap", False),
            ("odd", False),
        ],
    )
    @config.patch(force_disable_caches=True)
    def test_tiles_and_refusals(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal fold and unfold")

        def fn(x):
            image = x.sum(-1)
            h, w = image.shape[-2:]
            if kind in ("complete", "dynamic"):
                torch._check(h % 2 == 0)
                torch._check(w % 2 == 0)
            step = 1 if kind == "overlap" else 2
            columns = F.unfold(image, kernel_size=2, stride=step)
            return F.fold(columns, (h, w), kernel_size=2, stride=step).sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for batch, channels, depth in ((3, 5, 17), (5, 7, 23)):
            h, w = (16, 18) if kind == "dynamic" and batch == 5 else (12, 14)
            x = torch.randn(
                batch,
                channels,
                h + int(kind == "odd"),
                w,
                depth,
                device=device,
                requires_grad=training,
            )
            for axis in range(x.ndim):
                if kind != "dynamic" and axis in (2, 3):
                    torch._dynamo.mark_static(x, axis)
                else:
                    torch._dynamo.mark_dynamic(x, axis)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    (2 if training else 1) if kind in ("complete", "dynamic") else 4,
                )
            else:
                actual = compiled(x)
            self.assertEqual(counter.frame_count, 1)
            expected = fn(x)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual.stride(), expected.stride())
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @config.patch(force_disable_caches=True)
    def test_zero_accumulation_and_fresh_result(self, device):
        if torch.device(device).type != "mps":
            self.skipTest("Metal fold and unfold")

        def fn(x):
            tiles = F.unfold(x, kernel_size=2, stride=2)
            return x, F.fold(tiles, x.shape[-2:], kernel_size=2, stride=2)

        x = torch.zeros(3, 5, 12, 14, device=device)
        x[0, 0, 0, :5] = torch.tensor(
            [-0.0, 0.0, float("inf"), -float("inf"), float("nan")], device=device
        )
        for axis in (0, 1):
            torch._dynamo.mark_dynamic(x, axis)
        compiled = torch.compile(fn, fullgraph=True)
        source, actual = compiled(x)
        _, expected = fn(x)
        self.assertEqual(actual, expected, equal_nan=True)
        self.assertEqual(actual[0, 0, 0, :4].signbit(), expected[0, 0, 0, :4].signbit())
        self.assertEqual(actual.stride(), expected.stride())
        self.assertFalse(torch._C._is_alias_of(source, actual))
        zeros = torch.zeros_like(x).requires_grad_()
        output = compiled(zeros)[1]
        weight = torch.randn_like(output)
        self.assertEqual(torch.autograd.grad(output, zeros, weight)[0], weight)


class TestRegularIntegerSegmentFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["bounded", "unbounded", "rotated", "seeded", "ragged"])
    @config.patch(force_disable_caches=True)
    def test_segment_groups(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal segment scatter-add")

        def fn(x, ref):
            rows, width = x.shape
            group = ref.size(0)
            torch._check(group >= 2)
            if kind != "unbounded":
                torch._check(rows <= 64)
                torch._check(width <= 4096)
                torch._check(group <= 64)
                torch._check(width >= 2 * group)
            if kind != "ragged":
                torch._check(width % group == 0)
            labels = torch.arange(width, device=x.device)
            if kind == "rotated":
                labels = (labels + 1) % width
            index = (labels // group).unsqueeze(0).expand(rows, width)
            buckets = (
                (width + group - 1) // group if kind == "ragged" else width // group
            )
            seed = torch.full(
                (rows, buckets),
                17 if kind == "seeded" else 0,
                device=x.device,
                dtype=x.dtype,
            )
            return torch.scatter_add(seed, 1, index, x).bitwise_xor(31)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        for rows, width, group in ((7, 60, 5), (9, 77, 7)):
            width += int(kind == "ragged")
            x = torch.randint(
                -(2**31), 2**31, (rows, width), dtype=torch.int32, device=device
            )
            x[0, :group] = torch.iinfo(torch.int32).max
            x[1, :group] = torch.iinfo(torch.int32).min
            marker = torch.empty(group, device=device)
            for t in (x, marker):
                for dim in range(t.ndim):
                    torch._dynamo.maybe_mark_dynamic(t, dim)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x, marker)
                self.assertEqual(
                    sum(c.count("= async_compile.metal(") for c in codes),
                    1 if kind == "bounded" else 3,
                )
            else:
                actual = compiled(x, marker)
            expected = fn(x, marker)
            self.assertEqual(actual, expected)
            self.assertEqual(actual.stride(), expected.stride())
            self.assertEqual(counter.frame_count, 1)
            if kind == "bounded":
                wide = x.reshape(rows, -1, group).sum(-1, dtype=torch.int64)
                self.assertEqual(actual, wide.to(torch.int32).bitwise_xor(31))

    @config.patch(force_disable_caches=True)
    def test_offset_source_and_fresh_seed(self, device):
        if torch.device(device).type != "mps":
            self.skipTest("Metal segment scatter-add")

        def fn(x, ref):
            rows, width = x.shape
            group = ref.size(0)
            torch._check(rows <= 64)
            torch._check(width <= 4096)
            torch._check(group <= 64)
            torch._check(group >= 2)
            torch._check(width >= 2 * group)
            torch._check(width % group == 0)
            labels = (
                (torch.arange(width, device=x.device) // group)
                .unsqueeze(0)
                .expand(rows, width)
            )
            seed = torch.zeros((rows, width // group), device=x.device, dtype=x.dtype)
            return seed, torch.scatter_add(seed, 1, labels, x)

        storage = torch.randint(-1000, 1000, (8, 60), dtype=torch.int32, device=device)
        x, ref = storage[1:], torch.empty(5, device=device)
        compiled = torch.compile(fn, fullgraph=True, dynamic=True)
        seed, actual = compiled(x, ref)
        expected_seed, expected = fn(x, ref)
        self.assertEqual(seed, expected_seed)
        self.assertEqual(actual, expected)
        self.assertFalse(torch._C._is_alias_of(seed, actual))
        self.assertFalse(torch._C._is_alias_of(x, actual))
        seed.fill_(17)
        self.assertEqual(actual, expected)
        with self.assertRaises(RuntimeError):
            compiled(x[:, :-1], ref)
        self.assertEqual(compiled(x[:0], ref), fn(x[:0], ref))


class TestDiagonalRowReductionFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "kind,training",
        [
            ("covered", False),
            ("covered", True),
            ("offset", False),
            ("other_axis", False),
            ("row_limited", False),
            ("small", False),
        ],
    )
    @config.patch(force_disable_caches=True)
    def test_diagonal_coverage(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal diagonal reduction")

        def fn(x):
            if kind in ("covered", "small"):
                torch._check(x.size(1) <= x.size(0))
            dim = 1 if kind == "other_axis" else -1
            return x.sum(dim).diagonal(offset=int(kind == "offset")).sin()

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        shapes = (
            ((33, 17, 39), (39, 21, 45))
            if kind == "covered"
            else ((17, 11, 19), (23, 13, 27))
        )
        for a, b, width in shapes:
            if kind == "row_limited":
                a, b = b, a
            x = torch.randn(a, b, width, device=device, requires_grad=training)
            bounds = [(16, 64), (5, 15), (16, 64)]
            if kind == "covered":
                bounds = [(32, 64), (16, 24), (32, 64)]
            if kind == "row_limited":
                bounds[0], bounds[1] = bounds[1], bounds[0]
            for i, (lo, hi) in enumerate(bounds):
                torch._dynamo.mark_dynamic(x, i, min=lo, max=hi)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, x)
                self.assertEqual(
                    sum(c.count("= async_compile.metal(") for c in codes),
                    4 if training else (1 if kind == "covered" else 2),
                )
            else:
                actual = compiled(x)
            expected = fn(x)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual.stride(), expected.stride())
            self.assertEqual(counter.frame_count, 1)
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @config.patch(force_disable_caches=True)
    def test_returned_diagonal_keeps_alias(self, device):
        def fn(x):
            total = x.sum(-1)
            return total, total.diagonal()

        x = torch.randn(18, 12, 41, device=device)[1:, 1:, 1::2]
        for dim in range(x.ndim):
            torch._dynamo.mark_dynamic(x, dim)
        actual, expected = torch.compile(fn, fullgraph=True)(x), fn(x)
        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        self.assertEqual(actual[1].stride(), expected[1].stride())
        self.assertEqual(actual[1].storage_offset(), expected[1].storage_offset())
        self.assertTrue(torch._C._is_alias_of(*actual))


class TestRowReductionCropFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("kind", ["prefix", "offset", "shared", "unbounded", "broad"])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_rectangular_window(self, device, kind, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal cropped reduction")

        def fn(x, y):
            rows = x.sum(-1)
            start = 0 if kind == "prefix" else y.size(0)
            end = start + y.size(1)
            torch._check(end < x.size(1))
            result = rows[:, start:end].sin() + y
            return (rows, result) if kind == "shared" else (result,)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        shapes = (
            ((17, 79, 31, 32), (23, 83, 37, 48))
            if kind == "broad"
            else ((17, 128, 9, 32), (23, 139, 13, 48))
        )
        for rows, width, selected, depth in shapes:
            args = (
                torch.randn(rows, width, depth, device=device, requires_grad=training),
                torch.randn(rows, selected, device=device, requires_grad=training),
            )
            spatial = (70, 100) if kind == "broad" else (112, 160)
            kept = (20, 44) if kind == "broad" else (8, 14)
            for t, bounds in zip(
                args, (((16, 24), spatial, (16, 64)), ((16, 24), kept)), strict=True
            ):
                for dim, (lo, hi) in enumerate(bounds):
                    limits = {} if kind == "unbounded" else {"min": lo, "max": hi}
                    torch._dynamo.mark_dynamic(t, dim, **limits)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, *args)
                kernels = (
                    1 + int(training) + int(kind in ("shared", "unbounded", "broad"))
                )
                self.assertEqual(
                    sum(c.count("= async_compile.metal(") for c in codes), kernels
                )
            else:
                actual = compiled(*args)
            expected = fn(*args)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual[-1].stride(), expected[-1].stride())
            self.assertEqual(counter.frame_count, 1)
            if training:
                weights = tuple(torch.randn_like(t) for t in expected)
                self.assertEqual(
                    torch.autograd.grad(actual, args, weights),
                    torch.autograd.grad(expected, args, weights),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @config.patch(force_disable_caches=True)
    def test_discarded_nonfinite_nonlinear_gradient(self, device):
        def fn(x, y):
            start, width = y.shape
            torch._check(start + width < x.size(1))
            return x.square().sum(-1)[:, start : start + width].sin() + y

        x = torch.randn(18, 129, 65, device=device)[1:, 1:, 1::2]
        x[0, 0, 0] = float("nan")
        x[1, 0, 0] = float("inf")
        x.requires_grad_()
        y = torch.randn(17, 9, device=device, requires_grad=True)
        for t, bounds in (
            (x, ((16, 24), (112, 160), (16, 64))),
            (y, ((16, 24), (8, 14))),
        ):
            for dim, (lo, hi) in enumerate(bounds):
                torch._dynamo.mark_dynamic(t, dim, min=lo, max=hi)
        compiled = torch.compile(fn, fullgraph=True)
        actual, expected = compiled(x, y), fn(x, y)
        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        weight = torch.randn_like(expected)
        got = torch.autograd.grad(actual, (x, y), weight)
        want = torch.autograd.grad(expected, (x, y), weight)
        self.assertEqual(got, want, atol=2e-4, rtol=2e-4, equal_nan=True)
        self.assertTrue(want[0][:2, 0, 0].isnan().all().item())


class TestSharedIntegerMetalMatmul(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "kind", ["shared", "distinct", "retained", "broadcast", "alpha", "float"]
    )
    @config.patch(force_disable_caches=True)
    def test_shared_factor_and_refusals(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal integer matrix multiplication")

        def fn(a, b, c, other):
            if kind != "broadcast":
                torch._check(b.size(0) == c.size(0))
                torch._check(b.size(1) == c.size(1))
            lhs = a @ (b * 3)
            rhs = (other if kind == "distinct" else a) @ (c * 5)
            summed = torch.add(lhs, rhs, alpha=2 if kind == "alpha" else 1) + 7
            return (lhs, summed) if kind == "retained" else (summed,)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for m, k, n in ((17, 11, 31), (23, 13, 37)):
            shapes = ((m, k), (k, n), (k, 1 if kind == "broadcast" else n), (m, k))
            if kind == "float":
                args = tuple(
                    torch.randn(s, device=device, requires_grad=True) for s in shapes
                )
            else:
                args = tuple(
                    torch.randint(-(2**31), 2**31, s, device=device, dtype=torch.int32)
                    for s in shapes
                )
                args[0][0].fill_(-(2**31))
                args[1][:, 0].fill_(2**31 - 1)
                args[2][:, 0].fill_(-(2**31))
            for t in args:
                for dim in range(t.ndim):
                    if t.size(dim) > 1:
                        torch._dynamo.mark_dynamic(t, dim, min=2, max=256)
            if counter.frame_count == 0:
                actual, codes = run_and_get_code(compiled, *args)
                mm_calls = sum(
                    code.count("torch.ops.aten.mm.default(")
                    + code.count("extern_kernels.mm(")
                    + code.count("extern_kernels.addmm(")
                    for code in codes
                )
                if kind != "float":
                    self.assertEqual(mm_calls, 1 if kind == "shared" else 2)
                else:
                    self.assertGreater(mm_calls, 0)
            else:
                actual = compiled(*args)
            expected = fn(*args)
            self.assertEqual(
                actual,
                expected,
                atol=2e-4 if kind == "float" else 0,
                rtol=2e-4 if kind == "float" else 0,
            )
            self.assertEqual(actual[-1].stride(), expected[-1].stride())
            self.assertEqual(counter.frame_count, 1)
            if kind == "shared":
                a, b, c = [t.cpu().tolist() for t in args[:3]]
                mask = (1 << 32) - 1
                dot = sum(a[0][i] * (3 * b[i][0] + 5 * c[i][0]) for i in range(k)) + 7
                self.assertEqual(actual[0][0, 0].item() & mask, dot & mask)
            if kind == "float":
                weight = torch.randn_like(expected[0])
                self.assertEqual(
                    torch.autograd.grad(actual[0], args[:3], weight),
                    torch.autograd.grad(expected[0], args[:3], weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

    @parametrize("kind", ["small", "bounded", "singleton"])
    @config.patch(force_disable_caches=True)
    def test_raw_operands_and_singleton_dispatch(self, device, kind):
        if torch.device(device).type != "mps":
            self.skipTest("Metal integer matrix multiplication")

        def fn(a, b, c):
            torch._check(b.size(0) == c.size(0))
            torch._check(b.size(1) == c.size(1))
            if kind == "bounded":
                torch._check(b.numel() >= 4096)
            return a @ b + a @ c

        m = 17
        k, n = {"small": (11, 31), "bounded": (64, 64), "singleton": (1, 13)}[kind]
        args = tuple(
            torch.randint(-(2**31), 2**31, shape, dtype=torch.int32, device=device)
            for shape in ((m, k), (k, n), (k, n))
        )
        for t in args:
            for dim in range(t.ndim):
                if t.size(dim) > 1:
                    torch._dynamo.mark_dynamic(t, dim, min=2, max=128)
        actual, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self.assertEqual(actual, fn(*args))
        self.assertEqual(
            sum(
                code.count("torch.ops.aten.mm.default(")
                + code.count("extern_kernels.mm(")
                + code.count("extern_kernels.addmm(")
                for code in codes
            ),
            {"small": 2, "bounded": 1, "singleton": 1}[kind],
        )
        if kind == "singleton":
            # Existing singleton lowering handles one term and leaves addmm.
            self.assertTrue(any("extern_kernels.addmm(" in code for code in codes))
        for operand in args:
            self.assertFalse(torch._C._is_alias_of(actual, operand))


class TestParallelReductionFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("permuted", [False, True])
    @parametrize("training", [False, True])
    @config.patch(force_disable_caches=True)
    def test_dynamic_shared_input(self, device, permuted, training):
        if torch.device(device).type != "mps":
            self.skipTest("Metal kernel-count regression")

        def fn(x, y):
            right = x.transpose(0, 1) if permuted else x
            lhs = x.sum(-1)
            rhs = right.reshape(*y.shape, x.shape[-1]).amax(-1)
            return lhs.reshape(y.shape) + rhs

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        # Training adds one backward kernel; the forward's saved amax mask fuses
        # into the reduction, as with static shapes.
        expected_kernels = 1 + int(training)
        shapes = (
            ((6, 10, 32), (4, 15)),
            ((8, 15, 48), (5, 24)),
            ((9, 14, 17), (6, 21)),
        )
        for index, (source, target) in enumerate(shapes):
            x = torch.randn(source, device=device, requires_grad=training)
            y = torch.empty(target, device=device)
            for tensor in (x, y):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)

            if index == 0:
                actual, codes = run_and_get_code(compiled, x, y)
                self.assertEqual(
                    sum(code.count("= async_compile.metal(") for code in codes),
                    expected_kernels,
                )
            else:
                actual = compiled(x, y)
            expected = fn(x, y)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            if training:
                weight = torch.randn_like(expected)
                self.assertEqual(
                    torch.autograd.grad(actual, x, weight),
                    torch.autograd.grad(expected, x, weight),
                    atol=2e-4,
                    rtol=2e-4,
                )

        if not permuted:
            self.assertEqual(counter.frame_count, 1)


class TestReshapeExtentFusion(TestCase):
    """A realized producer and its consumer across a dynamic reshape.

    The reshape records x.numel() == y.numel() as s0*s1 == s2*s3. The dynamic
    graph should fuse as much as the static one: one kernel for the pointwise
    consumer. Static shapes do not fuse the reduction consumer either, because
    the producer's loops are only merged after fusion.
    """

    hw_classification = HardwareClassification.ACCELERATOR

    @staticmethod
    def _kernel_count(codes):
        return sum(
            code.count("= async_compile.metal(") + code.count("= async_compile.triton(")
            for code in codes
        )

    @parametrize("consumer", ["reduction", "pointwise"])
    @config.patch(force_disable_caches=True)
    def test_realized_producer_across_dynamic_reshape(self, device, consumer):
        if torch.device(device).type == "cpu":
            self.skipTest("Kernel-count regression is for SIMD GPU backends")

        def fn(x, y):
            z = x.exp()
            w = z.reshape(y.shape)
            return z, w.sum(-1) if consumer == "reduction" else w * y

        x = torch.randn(6, 10, device=device)
        y = torch.randn(4, 15, device=device)
        torch._dynamo.reset()
        static = torch.compile(fn, dynamic=False, fullgraph=True)
        _, static_codes = run_and_get_code(static, x, y)
        static_kernels = self._kernel_count(static_codes)
        self.assertEqual(static_kernels, 1 if consumer == "pointwise" else 2)

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for index, (source, target) in enumerate(
            (((6, 10), (4, 15)), ((8, 9), (12, 6)), ((5, 7), (7, 5)))
        ):
            x = torch.randn(source, device=device)
            y = torch.randn(target, device=device)
            for tensor in (x, y):
                for dim in range(tensor.ndim):
                    torch._dynamo.mark_dynamic(tensor, dim)
            if index == 0:
                actual, codes = run_and_get_code(compiled, x, y)
                self.assertEqual(self._kernel_count(codes), static_kernels)
            else:
                actual = compiled(x, y)
            self.assertEqual(actual, fn(x, y))
        self.assertEqual(counter.frame_count, 1)


class TestDynamicGroupNormFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @config.patch(force_disable_caches=True)
    def test_group_norm_silu_dynamic_batch_and_spatial(self, device):
        if torch.device(device).type == "cpu":
            self.skipTest("Kernel-count regression is for SIMD GPU backends")

        def fn(x, weight, bias):
            return F.silu(F.group_norm(x, 8, weight, bias))

        def kernel_count(codes):
            markers = ("= async_compile.metal(", "= async_compile.triton(")
            return sum(code.count(m) for code in codes for m in markers)

        weight = torch.randn(64, device=device)
        bias = torch.randn(64, device=device)
        x = torch.randn(2, 64, 12, 12, device=device)
        torch._dynamo.reset()
        static = torch.compile(fn, dynamic=False, fullgraph=True)
        _, static_codes = run_and_get_code(static, x, weight, bias)

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for index, shape in enumerate(((2, 64, 12, 12), (3, 64, 7, 9), (4, 64, 5, 16))):
            x = torch.randn(shape, device=device)
            for dim in (0, 2, 3):
                torch._dynamo.mark_dynamic(x, dim)
            if index == 0:
                actual, codes = run_and_get_code(compiled, x, weight, bias)
                self.assertEqual(kernel_count(codes), kernel_count(static_codes))
            else:
                actual = compiled(x, weight, bias)
            self.assertEqual(actual, fn(x, weight, bias), atol=1e-4, rtol=1e-4)
        self.assertEqual(counter.frame_count, 1)

    @config.patch(force_disable_caches=True)
    def test_group_norm_silu_dynamic_channels(self, device):
        if torch.device(device).type == "cpu":
            self.skipTest("Kernel-count regression is for SIMD GPU backends")

        def fn(x, weight, bias):
            return F.silu(F.group_norm(x, 4, weight, bias))

        def kernel_count(codes):
            markers = ("= async_compile.metal(", "= async_compile.triton(")
            return sum(code.count(m) for code in codes for m in markers)

        def inputs(shape):
            channels = shape[1]
            weight = torch.randn(channels, device=device, requires_grad=True)
            bias = torch.randn(channels, device=device, requires_grad=True)
            return torch.randn(shape, device=device, requires_grad=True), weight, bias

        def forward_backward(f, args):
            out = f(*args)
            return out, torch.autograd.grad(out, args, torch.ones_like(out))

        args = inputs((2, 8, 5, 6))
        torch._dynamo.reset()
        static = torch.compile(fn, dynamic=False)
        _, static_codes = run_and_get_code(forward_backward, static, args)

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        # mark_dynamic on channels conflicts with group_norm's Mod(C, 4) guard.
        compiled = torch.compile(fn, backend=counter, dynamic=True)
        for index, shape in enumerate(((2, 8, 5, 6), (3, 12, 7, 3), (4, 20, 4, 9))):
            args = inputs(shape)
            if index == 0:
                actual, codes = run_and_get_code(forward_backward, compiled, args)
                self.assertEqual(kernel_count(codes), kernel_count(static_codes))
            else:
                actual = forward_backward(compiled, args)
            self.assertEqual(actual, forward_backward(fn, args), atol=1e-3, rtol=1e-3)
        self.assertEqual(counter.frame_count, 1)


class TestGuardedShapeFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_compiler_cache_preserves_equality_guards(self, device):
        def fn(x, y):
            return y * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

        hits_before = counters["inductor"]["fxgraph_cache_hit"]
        with (
            fresh_cache(),
            config.patch(force_disable_caches=False, fx_graph_cache=True),
        ):
            # Reset only Dynamo between rounds, leaving the Inductor disk cache.
            for _ in range(2):
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="inductor", fullgraph=True)
                for left, right in [(128, 128), (96, 160), (256, 256), (72, 144)]:
                    x = torch.randn(17, left, device=device)
                    y = torch.randn(17, right, device=device)
                    for tensor in (x, y):
                        torch._dynamo.mark_dynamic(tensor, 0)
                        torch._dynamo.mark_dynamic(tensor, 1)
                    self.assertEqual(compiled(x, y), fn(x, y), atol=1e-4, rtol=1e-4)
        self.assertGreater(counters["inductor"]["fxgraph_cache_hit"], hits_before)

    @parametrize("training", [False, True])
    @parametrize("strided", [False, True])
    @parametrize("unequal_first", [False, True])
    def test_equal_and_unequal_widths(self, device, training, strided, unequal_first):
        def fn(x, y):
            return y * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

        graphs = []

        def backend(gm, inputs):
            graphs.append(gm)
            return torch._inductor.compile(gm, inputs)

        torch._dynamo.reset()
        widths = [(128, 128), (96, 160), (256, 256), (72, 144), (128, 128)]
        if unequal_first:
            widths[0], widths[1] = widths[1], widths[0]
        gpu = torch.device(device).type != "cpu"
        with config.patch(force_disable_caches=True, guarded_shape_fusion=True):
            compiled = torch.compile(fn, backend=backend, fullgraph=True)
            for left, right in widths:
                inputs = []
                for width in (left, right):
                    x = torch.randn(17, width * (2 if strided else 1), device=device)
                    if strided:
                        x = x[:, ::2]
                    x.requires_grad_(training)
                    torch._dynamo.mark_dynamic(x, 0)
                    torch._dynamo.mark_dynamic(x, 1)
                    inputs.append(x)
                codes = []
                # Preserve Dynamo's cache across calls; run_and_get_code resets it.
                with patch.object(GraphLowering, "save_output_code", codes.append):
                    actual = compiled(*inputs)
                    expected = fn(*inputs)
                    self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
                    if training:
                        weight = torch.randn_like(actual)
                        actual_grads = torch.autograd.grad(actual, inputs, weight)
                        expected_grads = torch.autograd.grad(expected, inputs, weight)
                        self.assertEqual(
                            actual_grads, expected_grads, atol=2e-4, rtol=2e-4
                        )
                if gpu and codes:
                    backend_name = (
                        "metal" if torch.device(device).type == "mps" else "triton"
                    )
                    self.assertEqual(
                        codes[0].count(f"= async_compile.{backend_name}("),
                        1 if left == right else 2,
                    )
            self.assertEqual(len(graphs), 2 if gpu else 1)

    @parametrize(
        "rows,left,right", [(0, 8, 8), (1, 8, 16), (3, 1, 1), (3, 1, 8), (3, 8, 1)]
    )
    def test_degenerate_dimensions(self, device, rows, left, right):
        def fn(x, y):
            return y * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

        torch._dynamo.reset()
        x = torch.randn(rows, left, device=device, requires_grad=True)
        y = torch.randn(rows, right, device=device, requires_grad=True)
        actual = torch.compile(fn, fullgraph=True, dynamic=True)(x, y)
        expected = fn(x, y)
        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        weight = torch.randn_like(actual)
        self.assertEqual(
            torch.autograd.grad(actual, (x, y), weight),
            torch.autograd.grad(expected, (x, y), weight),
            atol=2e-4,
            rtol=2e-4,
        )

    def test_disabled(self, device):
        def fn(x, y):
            return y * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

        torch._dynamo.reset()
        x = torch.randn(17, 128, device=device)
        y = torch.randn_like(x)
        for tensor in (x, y):
            torch._dynamo.mark_dynamic(tensor, 0)
            torch._dynamo.mark_dynamic(tensor, 1)
        with config.patch(guarded_shape_fusion=False, force_disable_caches=True):
            actual, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, y)
        self.assertEqual(actual, fn(x, y), atol=1e-4, rtol=1e-4)
        if torch.device(device).type != "cpu":
            backend_name = "metal" if torch.device(device).type == "mps" else "triton"
            self.assertEqual(
                sum(code.count(f"= async_compile.{backend_name}(") for code in codes), 2
            )


class TestEqualityGuardPolicy(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "scenario", ["equal", "unequal", "unbacked", "aot", "frozen", "no_dispatcher"]
    )
    def test_guard_policy(self, scenario):
        env = ShapeEnv()
        widths = []
        for name, value in [
            ("left", 128),
            ("right", 96 if scenario == "unequal" else 128),
        ]:
            if scenario == "unbacked":
                width = env.create_unbacked_symint()
                env.constrain_symbol_range(width.node.expr, 2, 1024)
            else:
                source = LocalSource(name)
                expr = env.create_symbol(value, source, dynamic_dim=DimDynamic.DYNAMIC)
                width = env.create_symintnode(expr, hint=value)
            widths.append(width)
        fake_mode = FakeTensorMode(shape_env=env)
        with fake_mode:
            x_value = torch.empty(17, widths[0], device="mps")
            y_value = torch.empty(17, widths[1], device="mps")
            reduced_value = x_value.mean(-1, keepdim=True)
            result_value = y_value * reduced_value
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = x_value
        y = graph.placeholder("y")
        y.meta["val"] = y_value
        reduction = graph.call_function(torch.ops.aten.mean.dim, (x, [-1], True))
        reduction.meta["val"] = reduced_value
        result = graph.call_function(torch.ops.aten.mul.Tensor, (y, reduction))
        result.meta["val"] = result_value
        graph.output(result)
        if scenario == "frozen":
            env.freeze()
        before = len(env.guards)
        with (
            V.set_aot_compilation(scenario == "aot"),
            compile_context(
                None if scenario == "no_dispatcher" else CompileContext(None)
            ),
            tracing(TracingContext(fake_mode)),
        ):
            guard_reduction_shape_equality(graph)
        self.assertEqual(
            len(env.guards) - before, int(scenario in ("equal", "unequal"))
        )
        self.assertEqual(
            widths[0].node.expr == widths[1].node.expr, scenario == "equal"
        )


# Workloads from CyrusD123/inductor-dynamic-fusion, commit 275f764.
def xsa_unsqueeze(output, xv):
    head_dim = xv.shape[-1]
    n_kv = xv.shape[2]
    n_heads = output.shape[2]
    torch._check(output.shape[3] == head_dim)
    torch._check(n_heads % n_kv == 0)
    n_rep = n_heads // n_kv

    vn = F.normalize(xv, dim=-1, eps=1e-6).unsqueeze(3)
    y = output.view(*output.shape[:2], n_kv, n_rep, head_dim)
    ps = (y * vn).sum(dim=-1, keepdim=True)
    cos_sim = ps.squeeze(-1).abs()
    proj_frac = cos_sim / y.norm(dim=-1).clamp(min=1e-6)
    result = (y - ps * vn).view_as(output)
    return result, cos_sim, proj_frac


def xsa_expand(output, xv):
    B, T, Hq, D = output.shape
    Hkv = xv.shape[2]
    torch._check(xv.shape[3] == D)
    torch._check(Hq % Hkv == 0)
    gs = Hq // Hkv

    v_exp = xv[:, :, :, None, :].expand(B, T, Hkv, gs, D).reshape(B, T, Hq, D)
    vn = F.normalize(v_exp, p=2, dim=-1, eps=1e-6)
    coeff = (output * vn).sum(dim=-1, keepdim=True)
    projected = output - coeff * vn
    cg = coeff.squeeze(-1).view(B, T, Hkv, gs)
    cos_sim = cg.abs()
    yg = output.view(B, T, Hkv, gs, D)
    proj_frac = cos_sim / yg.norm(dim=-1).clamp(min=1e-6)
    return projected, cos_sim, proj_frac


class TestXSAShapeFusion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("variant", ["unsqueeze", "expand"])
    @parametrize("inference", [False, True])
    @dtypes(torch.float32, torch.bfloat16)
    def test_original_reproduction(self, device, dtype, variant, inference):
        fn = xsa_unsqueeze if variant == "unsqueeze" else xsa_expand
        static_values = None
        static_counts = None
        dynamic_values = None
        tolerance = 0.02 if dtype == torch.bfloat16 else 2e-4
        configurations = [(False, False), (True, False)]
        if dtype == torch.bfloat16 and not inference:
            configurations.append((True, True))

        def baseline_simplify(self, expr):
            return sympy.expand(expr).xreplace(self.replacements)

        for dynamic, baseline in configurations:
            torch._dynamo.reset()
            torch.manual_seed(1234)
            x = torch.randn(
                1, 2048, 32, 64, device=device, dtype=dtype, requires_grad=not inference
            )
            v = torch.randn(
                1, 2048, 4, 64, device=device, dtype=dtype, requires_grad=not inference
            )
            weights = (
                torch.randn_like(x),
                torch.randn(1, 2048, 4, 8, device=device, dtype=dtype),
                torch.randn(1, 2048, 4, 8, device=device, dtype=dtype),
            )
            if dynamic:
                for tensor, dim in [
                    (x, 2),
                    (x, 3),
                    (v, 3),
                    (weights[0], 2),
                    (weights[0], 3),
                    (weights[1], 3),
                    (weights[2], 3),
                ]:
                    torch._dynamo.mark_dynamic(tensor, dim)

            def fwd_bwd():
                values = fn(x, v)
                if not inference:
                    torch.autograd.backward(list(values), list(weights))
                return values

            with (
                config.patch(
                    force_disable_caches=True, guarded_shape_fusion=not baseline
                ),
                patch.object(SizeVarAllocator, "simplify", baseline_simplify)
                if baseline
                else nullcontext(),
            ):
                actual, codes = run_and_get_code(
                    torch.compile(fwd_bwd),
                )
            expected = fn(x, v)
            self.assertEqual(actual, expected, atol=tolerance, rtol=tolerance)
            values = tuple(t.detach().clone() for t in actual)
            if not inference:
                values += (x.grad.detach().clone(), v.grad.detach().clone())
                # FP32 checks eager VJPs. BF16 dynamic gradients already differ
                # from both eager and compiled-static, so compare them against
                # the unoptimized dynamic compiler rather than masking a change.
                if dtype == torch.float32:
                    grads = torch.autograd.grad(expected, (x, v), weights)
                    self.assertEqual(
                        (x.grad, v.grad), grads, atol=tolerance, rtol=tolerance
                    )
            backend = "metal" if torch.device(device).type == "mps" else "triton"
            counts = [code.count(f"= async_compile.{backend}(") for code in codes]
            if baseline:
                self.assertEqual(values, dynamic_values, atol=tolerance, rtol=tolerance)
            elif dynamic:
                dynamic_values = values
                self.assertEqual(counts, static_counts)
                if dtype == torch.bfloat16 and not inference:
                    self.assertEqual(
                        values[:3], static_values[:3], atol=tolerance, rtol=tolerance
                    )
                else:
                    self.assertEqual(
                        values, static_values, atol=tolerance, rtol=tolerance
                    )
            else:
                static_values, static_counts = values, counts
                if torch.device(device).type == "mps":
                    self.assertEqual(
                        counts,
                        ([2] if inference else [2, 4])
                        if variant == "unsqueeze"
                        else ([1] if inference else [1, 2]),
                    )

    @parametrize("variant", ["unsqueeze", "expand"])
    @parametrize("kv", [2, 4, 8])
    @parametrize("strided", [False, True])
    def test_shape_sweep_gradients(self, device, variant, kv, strided):
        fn = xsa_unsqueeze if variant == "unsqueeze" else xsa_expand
        torch._dynamo.reset()
        compiled = torch.compile(fn, fullgraph=True)
        for heads, width in [(2 * kv, 16), (3 * kv, 24), (8 * kv, 32), (kv, 8)]:
            inputs = []
            for h in (heads, kv):
                t = torch.randn(1, 19, h, width * (2 if strided else 1), device=device)
                if strided:
                    t = t[..., ::2]
                inputs.append(t.requires_grad_())
                torch._dynamo.mark_dynamic(t, 3)
            if heads != kv:
                torch._dynamo.mark_dynamic(inputs[0], 2)
            actual = compiled(*inputs)
            expected = fn(*inputs)
            self.assertEqual(actual, expected, atol=2e-4, rtol=2e-4)
            weights = tuple(torch.randn_like(v) for v in actual)
            self.assertEqual(
                torch.autograd.grad(actual, inputs, weights),
                torch.autograd.grad(expected, inputs, weights),
                atol=2e-4,
                rtol=2e-4,
            )


instantiate_parametrized_tests(TestShapeRelationSimplify)
instantiate_parametrized_tests(TestEqualityGuardPolicy)
instantiate_device_type_tests(
    TestSplitHeadFusion, globals(), except_for=("xpu", "privateuse1"), allow_mps=True
)
instantiate_device_type_tests(
    TestDynamicCatSplitFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestCatSegmentFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestBroadcastExtremaFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestBroadcastSumFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestBroadcastVarianceFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestLastIntegerScanFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestBroadcastCummaxFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestIntegerScanDifferencesFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestFullIntegerTopkSumFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestPixelRoundTripFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestConstantIotaMaskFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestCompleteMaskedScatterFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestCompleteNonzeroRangeFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestCompleteOnehotCountsFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestCompleteBincountRangeFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestCoveredRangeSearchFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestKnownSortedRampFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestSingletonEmbeddingBagFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestIntegerIdentityMatmulFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestUnitContractionIntegerMatmul,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestSameSizeNearestFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestUnfoldWindowFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestLayerNormCropFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestNestedIntegerExtremaFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestCompleteImageTilesFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestRegularIntegerSegmentFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestDiagonalRowReductionFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestRowReductionCropFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestSharedIntegerMetalMatmul,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestParallelReductionFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestDynamicGroupNormFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestReshapeExtentFusion,
    globals(),
    except_for=("xpu", "privateuse1"),
    allow_mps=True,
)
instantiate_device_type_tests(
    TestGuardedShapeFusion, globals(), except_for=("xpu", "privateuse1"), allow_mps=True
)

instantiate_device_type_tests(
    TestXSAShapeFusion,
    globals(),
    except_for=("cpu", "xpu", "privateuse1"),
    allow_mps=True,
)

if __name__ == "__main__":
    run_tests()
