"""A transpose survives reduction over the last axis. Test later layout reads."""
import importlib.abc
import importlib.util
from pathlib import Path
import sys
import json

device, mode, root = sys.argv[1:]
if mode != "stock":
    class Override(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "torch._inductor.fx_passes.post_grad":
                return importlib.util.spec_from_file_location(fullname, Path(root).resolve()/mode/"torch/_inductor/fx_passes/post_grad.py")
    sys.meta_path.insert(0, Override())
import torch
from torch._dynamo.utils import counters

def maximum(x):
    y = torch.cat(x.split([2, 2],1),1)
    return y.amax(-1).as_strided((4,), (1,), 0) + 1

def total(x):
    y = torch.cat(x.split([2, 2],1),1)
    return y.sum(-1).as_strided((4,), (1,), 0) + 1

def mean(x):
    y = torch.cat(x.split([2, 2],1),1)
    return y.mean(-1).as_strided((4,), (1,), 0) + 1

for fn in (maximum, total, mean):
    for width in (1,3,16):
        x = torch.arange(16*width,device=device,dtype=torch.float32).reshape(4,4,width).transpose(0,1)
        torch._dynamo.reset()
        counters.clear()
        eager = fn(x)
        actual = torch.compile(fn,fullgraph=True,dynamic=False)(x)
        print(json.dumps(dict(device=device,mode=mode,operation=fn.__name__,width=width,
                              expected=eager.tolist(),actual=actual.tolist(),
                              correct=torch.allclose(eager,actual),
                              matches=counters["inductor"]["pattern_matcher_count"])),flush=True)
