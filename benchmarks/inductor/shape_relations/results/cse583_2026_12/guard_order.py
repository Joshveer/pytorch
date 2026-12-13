"""Run both table orders in one process and record cache hits and guard behavior."""
import json
import sys

device, order, cache = sys.argv[1:]
sys.argv = ["evaluate.py", device, "b5a0aeeb", "order"]
import evaluate as ev
from torch._dynamo.utils import counters

cases = [case for case in ev.cases() if case[1] == ev.products]
if order == "second":
    cases.reverse()
with ev.config.patch(force_disable_caches=cache == "off"):
    for label, fn, shapes in cases:
        counters.clear()
        record = ev.run(label, fn, shapes, True)
        record.update(label=label, order=order, cache=cache, device=device,
                      cache_counts={key: val for key, val in counters["inductor"].items()
                                    if "cache" in key and isinstance(val, int)})
        print(json.dumps(record), flush=True)
