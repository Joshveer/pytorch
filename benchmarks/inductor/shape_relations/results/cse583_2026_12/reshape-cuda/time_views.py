import sys
import time
import json
import statistics
from candidate import torch, shapes
from torch._inductor.utils import run_and_get_code

def fn(x, y):
    return x.amax(-1).reshape(y.shape) + y

for name, sizes in shapes.items():
    torch.manual_seed(583)
    torch._dynamo.reset()
    args = [torch.randn(s, device="cuda") for s in sizes]
    for x in args:
        for dim in range(x.ndim):
            torch._dynamo.mark_dynamic(x, dim)
    model = torch.compile(fn, fullgraph=True)
    result, code = run_and_get_code(model, *args)
    torch.testing.assert_close(result, fn(*args), check_stride=True)
    for _ in range(10):
        model(*args)
    times = []
    for _ in range(15):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(48):
            model(*args)
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1e6/48)
    print(json.dumps(dict(name=name, variant=sys.argv[1], samples=times, median=statistics.median(times),
                          gpu=torch.cuda.get_device_name())), flush=True)
