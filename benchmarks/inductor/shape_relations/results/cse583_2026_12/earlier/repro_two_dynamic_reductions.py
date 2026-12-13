"""Count Metal kernels for two independent product reductions.

For the size-swap benchmark, run once with --profile first-large and once
with --profile second-large. Include prove_first and prove_second as controls.
Set TORCH_LOGS=fusion,recompiles to see the scheduler's selected equalities.

On upstream PyTorch:
    python repro_two_dynamic_reductions.py static unrestricted prove_both

On the 583 branch:
    python repro_two_dynamic_reductions.py static unrestricted branch_guard prove_both
"""

import argparse
import ctypes
import statistics
import sys
import time


def run_case(device, specialization, profile=None):
    import torch
    from torch._inductor import config
    from torch._inductor.utils import run_and_get_code

    def fn(a, b, c, d):
        if specialization in ("prove_first", "prove_both"):
            torch._check(a.shape[-1] == b.shape[-1])
        if specialization in ("prove_second", "prove_both"):
            torch._check(c.shape[-1] == d.shape[-1])
        return (
            b * (a.prod(-1, keepdim=True) + 0.1),
            d * (c.prod(-1, keepdim=True) + 0.1),
        )

    def inputs(shapes, dynamic):
        vals = tuple(0.99 + 0.02 * torch.rand(shape, device=device) for shape in shapes)
        if dynamic:
            for t in vals:
                for dim in range(t.ndim):
                    torch._dynamo.mark_dynamic(t, dim)
        return vals

    torch._dynamo.reset()
    torch.manual_seed(583)
    count = 0

    def backend(gm, args):
        nonlocal count
        count += 1
        return torch._inductor.compile(gm, args)

    options = {"force_disable_caches": True}
    if hasattr(config, "guarded_shape_fusion"):
        options["guarded_shape_fusion"] = specialization == "branch_guard"
    dynamic = specialization != "static"
    with config.patch(options):
        compiled = torch.compile(fn, fullgraph=True, backend=backend, dynamic=None if dynamic else False)
        first, second = (17, 64), (23, 48)
        if profile:
            first, second = (1024, 257), (23, 48)
            if profile == "second-large":
                first, second = second, first
        equal = inputs((first, first, second, second), dynamic)
        actual, sources = run_and_get_code(compiled, *equal)
        torch.testing.assert_close(actual, fn(*equal))
        print(specialization, "equal widths:", sum(s.count("= async_compile.metal(") for s in sources))
        if profile:
            for _ in range(8):
                compiled(*equal)
            torch.mps.synchronize()
            samples = []
            for _ in range(15):
                start = time.perf_counter()
                for _ in range(32):
                    compiled(*equal)
                torch.mps.synchronize()
                samples.append((time.perf_counter() - start) * 1e6 / 32)
            print(profile, specialization, "warm queued us/call:", statistics.median(samples))
        if specialization in ("branch_guard", "unrestricted"):
            for first, second in ((True, False), (False, True), (False, False), (True, True)):
                rows_a, width_a = equal[0].shape
                rows_c, width_c = equal[2].shape
                if profile is None:
                    rows_a, width_a, rows_c, width_c = 19, 72, 31, 56
                args = inputs(((rows_a, width_a), (rows_a, width_a if first else width_a + 8),
                               (rows_c, width_c), (rows_c, width_c if second else width_c + (40 if profile is None else 8))), dynamic)
                before = count
                torch.testing.assert_close(compiled(*args), fn(*args))
                if profile:
                    print("width matches", first, second, "new graphs", count - before)
            print(specialization, "all four combinations match eager;", count, "compiled graphs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("first-large", "second-large"))
    parser.add_argument(
        "modes", nargs="+", choices=("static", "unrestricted", "branch_guard", "prove_first", "prove_second", "prove_both")
    )
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.exit(1, "This benchmark requires macOS and a Metal GPU.\n")
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    if not metal.MTLCreateSystemDefaultDevice():
        parser.exit(1, "No Metal GPU is visible to this process. Run in a GPU-enabled session.\n")

    import torch
    from torch._inductor import config

    if not torch.backends.mps.is_available():
        parser.exit(1, "This PyTorch runtime does not have an available MPS backend.\n")
    if "branch_guard" in args.modes and not hasattr(config, "guarded_shape_fusion"):
        parser.error("branch_guard requires the 583 guarded_shape_fusion pass")
    print(torch.__version__, torch.version.git_version)
    for mode in args.modes:
        run_case("mps", mode, args.profile)


if __name__ == "__main__":
    main()
