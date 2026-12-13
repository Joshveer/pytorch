"""Check split followed by cat, using the CPU repro functions with MPS inputs."""
import hashlib
import json
import runpy
import sys
from pathlib import Path

import torch
from torch._inductor import config
from torch._inductor.fx_passes import post_grad

root = Path(__file__).resolve().parent
source = root.parent / "inverse-check"
observe = runpy.run_path(str(source / "repro.py"))["fn"]
join = runpy.run_path(str(source / "alias.py"))["fn"]


def via_sin(x):
    return join(x).sin().as_strided((4,), (1,), 0) + 1


def original(x):
    return x.as_strided((4,), (1,), 0) + 1


def make_input(name):
    if name == "offset":
        return torch.arange(20., device="mps").view(5, 4)[1:]
    x = torch.arange(16., device="mps").view(4, 4)
    return x.t() if name == "transpose" else x


def details(result, x):
    return dict(stride=result.stride(), offset=result.storage_offset(),
                shares_input=torch._C._is_alias_of(result, x),
                values=result.tolist())


def measure(label, fn, compiled, name, dynamic):
    x = make_input(name)
    before = x.clone()
    ref = fn(x)
    actual = compiled(x)
    torch.mps.synchronize()
    row = dict(case=label, layout=name, dynamic=dynamic,
               input_stride=x.stride(), input_offset=x.storage_offset(),
               eager=details(ref,x), compiled=details(actual,x))
    row["wrong"] = int((~torch.isclose(actual,ref)).sum().item())
    row["layout_match"] = (actual.stride(),actual.storage_offset()) == (ref.stride(),ref.storage_offset())
    if fn is join:
        ref[0, 0] = -1
        row["eager_input_mutated"] = not torch.equal(x,before)
        actual[0, 0] = -1
        row["compiled_input_mutated"] = not torch.equal(x,before)
        row["input_after_write"] = x[0, 0].item()
    return row


assert torch.backends.mps.is_available()
if "--isolated" in sys.argv:
    config.force_disable_caches = True
print(json.dumps(dict(runtime=sys.prefix, version=torch.__version__,
                      native=torch.version.git_version,
                      post_grad_sha256=hashlib.sha256(Path(post_grad.__file__).read_bytes()).hexdigest())))
for dynamic in (False, True):
    for label, fn in [("read",observe),("return",join),("sin",via_sin),("control",original)]:
        order = ("contiguous", "offset", "transpose") if "--isolated" in sys.argv else ("offset","transpose","contiguous")
        for index, name in enumerate(order):
            if index == 0 or "--isolated" in sys.argv:
                torch._dynamo.reset()
                compiled = torch.compile(fn, fullgraph=True, dynamic=dynamic)
            try:
                print(json.dumps(measure(label,fn,compiled,name,dynamic)),flush=True)
            except Exception as err:
                print(json.dumps(dict(case=label,layout=name,dynamic=dynamic,error=str(err)[:800])),flush=True)
