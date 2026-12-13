"""Exercise in-bounds reads on different layouts and check a positive fusion control."""
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys

device, source = sys.argv[1:]
if source != "stock":
    class ReadPatch(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "torch._inductor.fx_passes.post_grad":
                return importlib.util.spec_from_file_location(fullname, Path(source).resolve())
    sys.meta_path.insert(0, ReadPatch())
import torch
from torch._dynamo.utils import counters

def run(x, sizes, dim, variant, dynamic):
    def fn(arg):
        joined = torch.cat(arg.split(sizes, dim), dim)
        if variant == "ordinary":
            return joined.square()
        if variant == "chain":
            joined = joined.transpose(0,1)
        if variant == "pointwise":
            joined = joined.sin()
        return joined.as_strided((2,3), (4,1), 1) + 1

    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(fn, fullgraph=True, dynamic=dynamic)
    reference = fn(x)
    actual = compiled(x)
    return dict(wrong=int((~torch.isclose(actual, reference,atol=1e-5,rtol=1e-5)).sum()),
                matches=counters["inductor"]["pattern_matcher_count"])

torch._inductor.config.force_disable_caches = True
for layout, x in {
    "dense":torch.arange(48.,device=device).view(6,8),
    "row-offset":torch.arange(56.,device=device).view(7,8)[1:],
    "transpose":torch.arange(48.,device=device).view(8,6).t(),
    "step":torch.arange(96.,device=device).view(6,16)[:,::2],
    "crop":torch.arange(60.,device=device).view(6,10)[:,1:9],
}.items():
    for split_sizes, axis in (([1,7],1),([1,2,5],-1),([3,3],0)):
        for consumer in ("ordinary","direct","chain","pointwise"):
            for dynamic in (False,True):
                record=dict(device=device,layout=layout,sizes=split_sizes,axis=axis,consumer=consumer,dynamic=dynamic)
                try:
                    record.update(run(x,split_sizes,axis,consumer,dynamic))
                except Exception as exc:
                    record["error"]=str(exc)[:260]
                print(json.dumps(record),flush=True)
