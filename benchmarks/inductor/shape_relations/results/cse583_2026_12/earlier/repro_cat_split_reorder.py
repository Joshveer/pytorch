import statistics
import time

import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code


def roundtrip(x, y):
    left = x.sum(-1)
    right = y.amax(-1)
    a, b = torch.cat((left, right), dim=1).split((left.size(1), right.size(1)), dim=1)
    return torch.cat((b.cos(), a.sin()), dim=1)


def direct(x, y):
    return torch.cat((y.amax(-1).cos(), x.sum(-1).sin()), dim=1)


def run_case(fn, inputs):
    with config.patch(force_disable_caches=True):
        compiled = torch.compile(fn, fullgraph=True)
        result, src = run_and_get_code(compiled, *inputs[0])
        torch.testing.assert_close(result, roundtrip(*inputs[0]))
        torch.testing.assert_close(compiled(*inputs[1]), roundtrip(*inputs[1]))
        torch.testing.assert_close(result, roundtrip(*inputs[0]), check_stride=True)
        count = sum(s.count("= async_compile.metal(") for s in src)
        return compiled, count, result.stride()


def median_us(fn, inputs):
    torch.mps.synchronize()
    start = time.perf_counter()
    for _ in range(60):
        fn(*inputs)
    torch.mps.synchronize()
    return (time.perf_counter() - start) * 1e6 / 60


def main():
    print(torch.__version__, torch.version.git_version, flush=True)
    torch.manual_seed(583)
    for shapes in (((17, 31, 16), (17, 47, 16)), ((128, 127, 64), (128, 191, 64))):
        inputs = [
            tuple(torch.randn(n + i, w + i, k + i, device="mps") for n, w, k in shapes)
            for i in (0, 2)
        ]
        for pair in inputs:
            for t in pair:
                for dim in range(t.ndim):
                    torch._dynamo.mark_dynamic(t, dim)
        torch._dynamo.reset()
        compiled = [run_case(fn, inputs) for fn in (roundtrip, direct)]
        for fn, count, stride in compiled:
            for _ in range(8):
                fn(*inputs[0])
            torch.mps.synchronize()
            print(shapes, count, stride, flush=True)
        samples = ([], [])
        for repeat in range(16):
            order = (0, 1) if repeat % 2 == 0 else (1, 0)
            for i in order:
                samples[i].append(median_us(compiled[i][0], inputs[0]))
        print("queued us per call, roundtrip/direct:", *(round(statistics.median(s), 2) for s in samples))


if __name__ == "__main__":
    main()
