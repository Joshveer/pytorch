import torch
import sys
import json
from torch._dynamo.utils import counters

device, kind, requires_grad = sys.argv[1:]
def fn(x,y):
    if kind == "view":
        return x.reshape(y.shape)
    if kind == "add":
        return x.reshape(y.shape) + y
    if kind == "sine":
        return x.sin().reshape(y.shape) + y
    return x.sum(-1).reshape(y.shape) + y

compiled = torch.compile(fn, fullgraph=True)
for src,tgt in [((40,84),(5,8,12,7)), ((8,15),(2,3,4,5))]:
    if kind == "sum":
        src = (*src,3)
    x=torch.arange(torch.Size(src).numel(),device=device,dtype=torch.float32).reshape(src).requires_grad_(requires_grad=="yes")
    y=torch.ones(tgt,device=device,requires_grad=requires_grad=="yes")
    for a in (x,y):
        for d in range(a.ndim):
            torch._dynamo.mark_dynamic(a,d)
    counters.clear()
    a=compiled(x,y)
    b=fn(x,y)
    print(json.dumps(dict(device=device,fn=kind,grad=requires_grad,shape=tgt,actual=a.stride(),expect=b.stride(),miss=int((a!=b).sum()),hits=counters["aot_autograd"]["autograd_cache_hit"])))
