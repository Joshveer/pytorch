"""Exercise view-like paths for the dynamic stride change without GPU compilation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"upstream-dec10"))
from compare import generate
if sys.argv[1] == "candidate":
    import candidate
    candidate.install()
else:
    generate(sys.argv[1])
import torch
from torch.testing._internal.two_tensor import TwoTensor
from torch._dynamo.testing import CompileCounter
from torch.fx.experimental import _config

def fn(x,y):
    return x.view(y.shape)

def view_copy(x,y):
    return torch.ops.aten.view_copy.default(x, y.shape)

def reshape(x,y):
    return x.reshape(y.shape)

def inferred(x,y):
    return x.view(y.shape[0], y.shape[1], -1, y.shape[3])

def mutated(x,y):
    x.view(y.shape).add_(1)
    return x

def batched(x,y):
    return torch.vmap(fn)(x,y)

def check(a,b,inputs):
    x,xe = inputs
    torch.testing.assert_close(a,b,check_stride=True)
    assert a.storage_offset()==b.storage_offset()
    assert a.is_conj()==b.is_conj() and a.is_neg()==b.is_neg()
    assert torch._C._is_alias_of(a,x) == torch._C._is_alias_of(b,xe)
    torch.testing.assert_close(x,xe,check_stride=True)

def probe(name,op=fn):
    torch._dynamo.reset()
    count = CompileCounter()
    f = torch.compile(op,backend=count, fullgraph=True, dynamic=True)
    for src,dst in (((40,84),(5,8,12,7)),((8,15),(2,3,4,5))):
        def make():
            x = torch.arange(src[0]*src[1]+9, dtype=torch.float32)[9:].reshape(src)
            if name == "subclass":
                x = TwoTensor(x, torch.arange(x.numel()+9,dtype=x.dtype)[9:].reshape(src))
            elif name=="vmap":
                x = x.unsqueeze(0).expand(3,-1,-1)
            elif name=="conj":
                x=x.to(torch.complex64).conj()
            elif name=="negative":
                x=x._neg_view()
            elif name=="trailing-one":
                x=x.as_strided((x.numel(),1),(1,9))
            elif name=="expand":
                x=x[0:1].expand(src)
            elif name=="strided":
                x=torch.arange(x.numel()*2,dtype=x.dtype)[::2].reshape(src)
            elif name=="transpose":
                x=x.T
            return x
        if name=="trailing-one" or name=="target-one":
            dst=(*dst,1)
        if name=="vmap":
            dst=(3,*dst)
        x,xe=make(),make()
        y=torch.empty(dst)
        a=f(x,y)
        b=op(xe,y)
        if name=="subclass":
            check(a.a,b.a,(x.a,xe.a))
            check(a.b,b.b,(x.b,xe.b))
        else:
            check(a,b,(x,xe))
    print(name,"PASS",count.frame_count)

for name,op in [('subclass',fn),('view',fn),('vmap',batched),('view_copy',view_copy), ('reshape',reshape),('conj',fn),('negative',fn),('inferred',inferred), ('trailing-one',fn),('target-one',fn),('strided',fn),('transpose',reshape),('expand',reshape),('mutate',mutated),('backed_size_oblivious',fn)]:
    try:
        with _config.patch(backed_size_oblivious=name=='backed_size_oblivious'):
            probe(name,op)
    except Exception as e:
        print(name,type(e).__name__,str(e)[:280])
