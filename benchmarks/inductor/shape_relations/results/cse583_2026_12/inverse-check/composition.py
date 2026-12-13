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

def run(variant, dynamic):
    def fn(x):
        if variant == "clone-view":
            u = x.clone().view(2,8)
        elif variant == "view-clone":
            u = x.view(2,8).clone()
        elif variant == "clone-transpose":
            u = x.clone().t()
        else:
            u = x.view(2,8)
        y = torch.cat(u.split([u.size(1)//2]*2,1),1)
        return y.as_strided((4,),(1,),0)+1

    torch._dynamo.reset()
    counters.clear()
    x = torch.arange(20.,device=device).view(5,4)[1:]
    expected = fn(x)
    actual = torch.compile(fn, fullgraph=True,dynamic=dynamic)(x)
    return dict(variant=variant,dynamic=dynamic,expected=expected.tolist(),actual=actual.tolist(),
                matches=counters["inductor"]["pattern_matcher_count"],correct=torch.equal(actual,expected))

torch._inductor.config.force_disable_caches = True
for variant in ("clone-view","view-clone","clone-transpose","view"):
    for dynamic in (False,True):
        print(json.dumps(run(variant,dynamic)),flush=True)
