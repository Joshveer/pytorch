"""Benchmark the same dynamic reshape workload with two PyTorch environments.

Run with a Metal GPU:
    python benchmark_rank4_reshape.py --compare /path/to/baseline/python /path/to/patched/python
"""

import argparse
import json
import statistics
import subprocess
import sys
import time


CASES = {
    "2D to 3D control": ((6, 10), (3, 4, 5), 32),
    "2D to 4D small": ((8, 15), (2, 3, 4, 5), 32),
    "2D to 4D large": ((40, 84), (5, 8, 12, 7), 256),
    "4D to 2D large": ((5, 8, 12, 7), (40, 84), 256),
}


def measure():
    import torch
    from torch._inductor import config
    from torch._inductor.utils import run_and_get_code

    def workload(x, y):
        return x.amax(-1).reshape(y.shape) + y

    def sample(compiled, inputs, synchronized):
        runs = 32 if synchronized else 64
        torch.mps.synchronize()
        start = time.perf_counter_ns()
        for _ in range(runs):
            compiled(*inputs)
            if synchronized:
                torch.mps.synchronize()
        torch.mps.synchronize()
        return (time.perf_counter_ns() - start) / runs / 1_000

    torch.manual_seed(583)
    results = {}
    for name, (source, target, width) in CASES.items():
        torch._dynamo.reset()
        inputs = (
            torch.randn(*source, width, device="mps"),
            torch.randn(*target, device="mps"),
        )
        for tensor in inputs:
            for axis in range(tensor.ndim):
                torch._dynamo.mark_dynamic(tensor, axis)

        with config.patch(force_disable_caches=True):
            compiled = torch.compile(workload, fullgraph=True)
            actual, code = run_and_get_code(compiled, *inputs)
            torch.testing.assert_close(actual, workload(*inputs), check_stride=True)
            kernels = sum(source.count("= async_compile.metal(") for source in code)
            for _ in range(24):
                compiled(*inputs)
            queued = []
            synchronized = []
            for _ in range(12):
                queued.append(sample(compiled, inputs, False))
                synchronized.append(sample(compiled, inputs, True))
            results[name] = {
                "kernels": kernels,
                "queued_us": statistics.median(queued),
                "synchronized_us": statistics.median(synchronized),
            }
    return results


def compare(baseline, patched):
    runs = {baseline: [], patched: []}
    # Repeat each build in fresh processes and reverse the order for the second pair.
    for python in (baseline, patched, patched, baseline):
        output = subprocess.check_output([python, __file__], text=True)
        runs[python].append(json.loads(output))
    print(json.dumps({"baseline": runs[baseline], "patched": runs[patched]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE_PYTHON", "PATCHED_PYTHON"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        json.dump(measure(), sys.stdout)
        print()
