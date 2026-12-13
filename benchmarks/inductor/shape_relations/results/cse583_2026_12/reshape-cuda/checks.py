import json, sys
from pathlib import Path
from candidate import torch, shapes
variant = sys.argv[1]
out = Path(".")
def mark(*args):
    for tensor in args:
        for i,size in enumerate(tensor.shape):
            if size > 1:
                torch._dynamo.mark_dynamic(tensor,i)

def view(x, target):
    return x.reshape(target.shape)

def fn(x, y):
    return x.amax(-1).reshape(y.shape)+y

torch.manual_seed(583)
rows = []
for name in ("offset", "copy", "singleton", "empty", "channels_last", "stride2"):
    a = torch.randn(9,15,device="cuda")[1:]
    s = (2,3,4,5)
    if name == "copy":
        a = a.T
    if name == "empty":
        a = a[:0]
        s = (0,3,4,5)
    if name == "singleton":
        s = (1,3,8,5)
    if name == "channels_last":
        a = torch.randn(s,device="cuda").to(memory_format=torch.channels_last)
        s = (3,2,5,4)
    if name == "stride2":
        a = torch.randn(8,30,device="cuda")[:,::2]
    target = torch.empty(s,device="cuda")
    mark(a, target)
    torch._dynamo.reset()
    expect = view(a,target)
    actual = torch.compile(view,fullgraph=True)(a,target)
    torch.testing.assert_close(actual,expect,check_stride=True)
    assert actual.storage_offset()==expect.storage_offset()
    assert torch._C._is_alias_of(actual,a)==torch._C._is_alias_of(expect,a)
    rows.append(dict(name=name,stride=actual.stride(),offset=actual.storage_offset(),alias=torch._C._is_alias_of(actual,a)))
for operator in ("amax", "sum", "mean"):
    def formula(x, y):
        return getattr(x,operator)(-1).reshape(y.shape) + y
    torch._dynamo.reset()
    count=[]
    def backend(gm, example):
        count.append(1)
        return torch._inductor.compile(gm,example)
    compiled = torch.compile(formula,backend=backend,fullgraph=True)
    for name in ("large","small","cross","large","control","rank5"):
        args = [torch.randn(s,device="cuda",requires_grad=True) for s in shapes[name]]
        mark(*args)
        actual = compiled(*args)
        expect = formula(*args)
        torch.testing.assert_close(actual,expect,check_stride=True,atol=2e-4,rtol=2e-4)
        seed = torch.randn_like(expect)
        torch.testing.assert_close(torch.autograd.grad(actual,args,seed),torch.autograd.grad(expect,args,seed),atol=2e-4,rtol=2e-4)
        rows.append(dict(name=name,op=operator,graphs=len(count),gradient="pass"))
(out / f"{variant}-checks.json").write_text(json.dumps(rows,indent=2))
print(rows)
