"""Use the same physical PyTorch tree and cache path for the before and after runs."""
import json
import sys
import torch
from torch._dynamo.utils import counters
from torch._inductor.codecache import torch_key

device, phase = sys.argv[1:]
def fn(x,y):
    return x.reshape(y.shape) + y

compiled = torch.compile(fn, fullgraph=True)
shapes = [((40,84),(5,8,12,7)), ((8,15),(2,3,4,5)), ((40,84),(5,8,12,7))]
for src, tgt in shapes:
    x = torch.arange(src[0]*src[1],device=device,dtype=torch.float32).reshape(src).requires_grad_()
    y = torch.ones(tgt,device=device,requires_grad=True)
    for tensor in (x,y):
        for dim in range(tensor.ndim):
            torch._dynamo.mark_dynamic(tensor,dim)
    counters.clear()
    actual=compiled(x,y)
    expected=fn(x,y)
    mismatches=int((actual!=expected).sum())
    assert mismatches == (44 if phase=="before" and src==(8,15) else 0)
    print(json.dumps(dict(phase=phase,device=device,src=src,target=tgt,wrong=mismatches,
                          torch_key=torch_key().hex(),stride=actual.stride(),
                          cache=dict(counters["aot_autograd"]))),flush=True)
