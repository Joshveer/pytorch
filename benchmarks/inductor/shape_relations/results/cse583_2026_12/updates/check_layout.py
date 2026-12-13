"""Run the team's two cat/split regressions on the selected revision."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
sys.argv = ["evaluate.py", "mps",sys.argv[1],"layout"]
import evaluate as ev
import torch

for visible in (False,True):
    for scalar in (False,True):
        for static in (False,True):
            def fn(x,y):
                if scalar:
                    torch._check(y.size(1) <= x.size(1))
                split = x.size(1) if scalar else [x.size(1),y.size(1)]
                a,b = torch.cat((x,y),dim=1).split(split,dim=1)
                if visible:
                    return a,b,a.sin()
                return (a.sin().as_strided((2,2),(3,1)),)
            torch._dynamo.reset()
            x = torch.linspace(-2,2,17*31,device="mps").reshape(31,17).T
            y = torch.randn(23,17,device="mps").T if visible else torch.randn(17,23,device="mps")
            if not static:
                for t in (x,y):
                    torch._dynamo.mark_dynamic(t,1)
            expected = fn(x,y)
            actual = torch.compile(fn,fullgraph=True,dynamic=False if static else None)(x,y)
            values = all(torch.allclose(a,b,atol=1e-5,rtol=1e-5) for a,b in zip(actual,expected))
            record = dict(revision=ev.revision,visible=visible,scalar=scalar,static=static,values=values)
            if visible:
                record["metadata"]=all((a.stride(),a.storage_offset())==(b.stride(),b.storage_offset())
                                       for a,b in zip(actual[:2],expected[:2]))
                record["aliasing"]=torch._C._is_alias_of(actual[0],actual[1]) and all(
                    not torch._C._is_alias_of(actual[0],t) for t in (x,y))
            print(json.dumps(record),flush=True)
