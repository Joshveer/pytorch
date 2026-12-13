"""Measure first-shape dependence while keeping one compiled function alive."""
import json
import statistics
import sys
import time
device, order, speculation = sys.argv[1:]
sys.argv = ["evaluate.py", device, "b5a0aeeb", "stream"]
import evaluate as ev
import torch

torch.manual_seed(583)
def make(shape):
    x = 1 + .005 * torch.randn(shape, device=device)
    for dim in (0, 1):
        torch._dynamo.mark_dynamic(x, dim)
    return x

big = (1024, 257)
small = (23, 48)
inputs = {key: tuple(make(s) for s in shapes) for key, shapes in [
    ("first", [big, big, small, small]), ("second", [small, small, big, big])]}
graphs = []
def backend(gm, args):
    graphs.append(1)
    return torch._inductor.compile(gm, args)

with ev.config.patch({"triton.cudagraphs": False, "guarded_shape_fusion": speculation=="on"}):
    compiled = torch.compile(ev.products, backend=backend, fullgraph=True)
    sequence = [order, "first" if order == "second" else "second", order]
    transitions = []
    for label in sequence:
        args = inputs[label]
        ev.sync()
        start = time.perf_counter()
        result = compiled(*args)
        ev.sync()
        transitions.append([label, len(graphs), time.perf_counter()-start])
        torch.testing.assert_close(result, ev.products(*args), atol=2e-4, rtol=2e-4)
    for _ in range(12):
        for args in inputs.values():
            compiled(*args)
    samples = {key: [] for key in inputs}
    for k in range(24):
        for key in list(inputs)[::1 if k%2 else -1]:
            args = inputs[key]
            ev.sync()
            start = time.perf_counter()
            for _ in range(48):
                compiled(*args)
            ev.sync()
            samples[key].append((time.perf_counter()-start)*1e6/48)
    print(json.dumps(dict(device=device, order=order, speculation=speculation, transitions=transitions,
                          samples=samples, median={k:statistics.median(v) for k,v in samples.items()},
                          graphs=len(graphs))))
