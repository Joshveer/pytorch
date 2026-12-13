"""Compare core examples on a release build using default Inductor behavior."""
import json
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inverse-check'))
from repro import fn as join_read
from alias import fn as join
device = sys.argv[1]
print(json.dumps(dict(version=torch.__version__,sha=torch.version.git_version,device=device)))
for dynamic in (False,True):
    for label,x in (("offset",torch.arange(20.,device=device).view(5,4)[1:]),
                    ("transpose",torch.arange(16.,device=device).view(4,4).t()),
                    ("plain",torch.arange(16.,device=device).view(4,4))):
        for func in (join_read,join):
            torch._dynamo.reset()
            y = torch.compile(func,dynamic=dynamic,fullgraph=True)(x)
            expected = func(x)
            print(json.dumps(dict(dynamic=dynamic,case=label,read=func is join_read,
                                  diff=int((y!=expected).sum()),compiled=y.flatten()[:4].tolist(),
                                  eager=expected.flatten()[:4].tolist(),alias=torch._C._is_alias_of(x,y))))
