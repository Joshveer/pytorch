import statistics
import time

import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code


def roundtrip(x, y):
    return x.amax(-1).reshape(y.shape) + y


def direct(x, y):
    return (x.amax(-1) + y.reshape(x.shape[:-1])).reshape(y.shape)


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
    for shapes in (
        (((8, 15, 32), (2, 3, 4, 5)), ((10, 21, 32), (3, 5, 2, 7))),
        (((40, 84, 256), (5, 8, 12, 7)), ((42, 120, 128), (5, 7, 12, 12))),
    ):
        inputs = [
            tuple(torch.randn(shape, device="mps") for shape in pair)
            for pair in shapes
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
