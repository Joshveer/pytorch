"""Compare static and dynamic Inductor fusion on MPS or CUDA.

Run: python repro_dynamic_fusion.py --device mps
For scheduler decisions, set TORCH_LOGS=fusion before running.
The printed count is generated shader/kernel definitions.
"""

import argparse

import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code


def reduce_unsqueeze(x, y):
    return y * (x.amax(-1).unsqueeze(-1) + 0.1)


def reduce_keepdim(x, y):
    return y * (x.amax(-1, keepdim=True) + 0.1)


def reshape_reduction(x, y):
    return x.amax(-1).reshape(y.shape) + y


def check_case(name, fn, first_shapes, next_shapes, device, marker):
    counts = []
    for dynamic in (False, True):
        torch._dynamo.reset()
        args = tuple(torch.randn(shape, device=device) for shape in first_shapes)
        if dynamic:
            for arg in args:
                for axis in range(arg.ndim):
                    torch._dynamo.mark_dynamic(arg, axis)
        with config.patch(force_disable_caches=True):
            compiled = torch.compile(fn, fullgraph=True, dynamic=None if dynamic else False)
            result, sources = run_and_get_code(compiled, *args)
            torch.testing.assert_close(result, fn(*args))
            counts.append(sum(source.count(marker) for source in sources))
            if dynamic:
                followup = tuple(torch.randn(shape, device=device) for shape in next_shapes)
                torch.testing.assert_close(compiled(*followup), fn(*followup))
    print(f"{name}: static={counts[0]}, dynamic={counts[1]}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("mps", "cuda"), default="mps")
    args = parser.parse_args()
    torch.manual_seed(583)
    marker = "= async_compile." + ("metal(" if args.device == "mps" else "triton(")
    print(f"PyTorch {torch.__version__}, commit {torch.version.git_version}, device {args.device}")
    cases = [
        ("amax then unsqueeze", reduce_unsqueeze, ((11, 32), (11, 32)), ((13, 48), (13, 64))),
        ("amax keepdim control", reduce_keepdim, ((11, 32), (11, 32)), ((13, 48), (13, 64))),
        ("reshape 2D to 3D control", reshape_reduction, ((6, 10, 32), (3, 4, 5)), ((8, 15, 32), (4, 5, 6))),
        ("reshape 2D to 4D", reshape_reduction, ((8, 15, 32), (2, 3, 4, 5)), ((10, 21, 32), (3, 5, 2, 7))),
        ("reshape 4D to 2D", reshape_reduction, ((2, 3, 4, 5, 32), (8, 15)), ((3, 5, 2, 7, 32), (10, 21))),
    ]
    for name, fn, first_shapes, next_shapes in cases:
        check_case(name, fn, first_shapes, next_shapes, args.device, marker)


if __name__ == "__main__":
    main()
