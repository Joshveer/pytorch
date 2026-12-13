from pathlib import Path
import statistics
import time
import torch
from torch._inductor import config, scheduler

assert torch.backends.mps.is_available()
assert Path(scheduler.__file__).resolve().is_relative_to(Path("work/team-b5a0aeeb").resolve())
print(torch.__version__, torch.version.git_version, scheduler.__file__)
def fn(x, y):
    return y * (x.amax(-1, keepdim=True) + 0.1)

def inputs(width):
    pair = [torch.randn(1024, w, device="mps") for w in (256, width)]
    for v in pair:
        torch._dynamo.mark_dynamic(v, 1)
    return pair

torch.manual_seed(583)
cases = [inputs(width) for width in (256, 192, 256)]
for guard in (False, True):
    torch._dynamo.reset()
    with config.patch(guarded_shape_fusion=guard, **{"triton.cudagraphs": False}):
        compiled = torch.compile(fn, fullgraph=True)
        for pair in cases:
            torch.testing.assert_close(compiled(*pair), fn(*pair))
        for _ in range(10):
            compiled(*cases[0])
        samples = []
        for _ in range(15):
            torch.mps.synchronize()
            start = time.perf_counter()
            for _ in range(32):
                compiled(*cases[0])
            torch.mps.synchronize()
            samples.append((time.perf_counter()-start)*1e6/32)
        print("guard", guard, "mixed widths correct; median warm us", statistics.median(samples))
