"""Exercise default split-cat training behavior with and without the local guard."""
from pathlib import Path
import importlib.abc
import importlib.util
import json
import sys
device, source = sys.argv[1:]
if source != "stock":
    class Overlay(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname=="torch._inductor.fx_passes.post_grad":
                return importlib.util.spec_from_file_location(fullname,Path(source).resolve())
    sys.meta_path.insert(0, Overlay())
import torch

def loss(x):
    joined = torch.cat(x.split([2,2],dim=1),dim=1)
    return joined.as_strided((4,), (1,), 0).square().sum()

def pointwise_loss(x):
    joined = torch.cat(x.split([2,2],dim=1),dim=1)
    return joined.sin().as_strided((4,), (1,), 0).square().sum()

torch._inductor.config.force_disable_caches = True
for dynamic in (False, True):
    for fn in (loss,pointwise_loss):
        for name,x in (("plain",torch.arange(16.,device=device).view(4,4)),
                       ("offset",torch.arange(20.,device=device).view(5,4)[1:]),
                       ("transpose",torch.arange(16.,device=device).view(4,4).t())):
            x.requires_grad_()
            torch._dynamo.reset()
            row = dict(device=device,fn=fn.__name__,dynamic=dynamic,layout=name,revision=torch.version.git_version)
            try:
                ref=fn(x)
                expected,=torch.autograd.grad(ref,x)
                actual=torch.compile(fn,fullgraph=True,dynamic=dynamic)(x)
                gradient,=torch.autograd.grad(actual,x)
                row.update(reference=float(ref.detach()),value=float(actual.detach()),
                           output_ok=torch.allclose(ref,actual,rtol=1e-4,atol=1e-5),
                           wrong_gradients=int((~torch.isclose(expected,gradient,rtol=1e-4,atol=1e-5)).sum()))
            except Exception as exc:
                row['error']=str(exc)[:300]
            print(json.dumps(row),flush=True)
