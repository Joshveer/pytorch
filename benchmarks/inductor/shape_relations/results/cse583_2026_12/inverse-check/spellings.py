"""Check which equivalent ways to split a matrix reach the observed behavior."""
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys

device, source = sys.argv[1:]
if source != "stock":
    class Override(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "torch._inductor.fx_passes.post_grad":
                return importlib.util.spec_from_file_location(fullname, Path(source).resolve())

    sys.meta_path.insert(0, Override())
import torch
from torch._dynamo.utils import counters
torch._inductor.config.force_disable_caches=True

def split_sizes(x):
    return x.split([2, 2], dim=1)

def split_width(x):
    return x.split(2, dim=1)

def chunk(x):
    return x.chunk(2, dim=1)

def tensor_split(x):
    return torch.tensor_split(x,2,dim=1)

def slicing(x):
    return (x[:, :2],x[:,2:])

def split_negative(x):
    return x.split([2,2],dim=-1)

for fn in [split_sizes,split_width,chunk,tensor_split,slicing,split_negative]:
    for dynamic in (False, True):
        for case in ("offset","transpose","return"):
            def graph(x):
                y = torch.cat(fn(x), dim=1)
                if case == "return":
                    return y
                return y.as_strided((4,), (1,), 0) + 1
            x=torch.arange(16.,device=device).view(4,4)
            if case=="transpose":
                x=x.t()
            if case=="offset":
                x=torch.arange(20.,device=device).view(5,4)[1:]
            torch._dynamo.reset()
            counters.clear()
            row=dict(fn=fn.__name__,layout=case,dynamic=dynamic,device=device)
            try:
                out=torch.compile(graph,fullgraph=True,dynamic=dynamic)(x)
                row.update(wrong=int((out!=graph(x)).sum()),alias=torch._C._is_alias_of(x,out),
                           matches=counters["inductor"]["pattern_matcher_count"])
            except Exception as exc:
                row["error"]=str(exc)[:250]
            print(json.dumps(row),flush=True)
