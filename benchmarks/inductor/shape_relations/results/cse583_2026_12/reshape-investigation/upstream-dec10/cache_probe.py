"""Fresh process per configuration. Test if cached code changes the output layout."""
import json
import sys
import torch
from torch._functorch import config as functorch
from torch._inductor import config
from torch._dynamo.utils import counters

device, mode, order = sys.argv[1:]
if mode == "no-aot":
    functorch.enable_autograd_cache = False
if mode == "no-fx":
    config.fx_graph_cache = False
if mode == "off":
    config.force_disable_caches = True

def fn(x, y):
    return x.amax(-1).reshape(y.shape) + y

torch.manual_seed(583)
sizes = {"A": ((40,84,256), (5,8,12,7)), "B": ((8,15,32), (2,3,4,5))}
model = torch.compile(fn, fullgraph=True)
for key in order:
    counters.clear()
    args = [torch.randn(s, device=device, requires_grad=True) for s in sizes[key]]
    for t in args:
        for i in range(t.ndim):
            torch._dynamo.mark_dynamic(t, i)
    expected = fn(*args)
    actual = model(*args)
    misses = int((~torch.isclose(actual, expected)).sum())
    cache = {k:v for group in ('aot_autograd','inductor') for k,v in counters[group].items()
             if 'cache' in k and isinstance(v,int)}
    print(json.dumps(dict(mode=mode,order=order,key=key,wrong=misses,cache=cache,
                          stride=actual.stride(),expected=expected.stride(),version=torch.version.git_version)))
