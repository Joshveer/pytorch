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
from torch._dynamo.testing import CompileCounter

def fn(x, y):
    return x.view(y.shape)

cases = [
    ((40,84),(5,8,12,7)),
    ((8,15),(2,3,4,5)),
    ((42,120),(5,7,12,12)),
    ((60,130),(10,6,13,10)),
]
for grad in (False,True):
    for dynamic in (True,False):
        torch._dynamo.reset()
        count = CompileCounter()
        compiled = torch.compile(fn, backend=count, fullgraph=True, dynamic=True if dynamic else None)
        for src, dst in cases:
            x = torch.arange(src[0]*src[1]+9, dtype=torch.float32)[9:].reshape(src).requires_grad_(grad)
            y = torch.empty(dst)
            if not dynamic:
                for t in (x,y):
                    for i in range(t.ndim):
                        torch._dynamo.mark_dynamic(t,i)
            actual = compiled(x,y)
            expected = fn(x,y)
            torch.testing.assert_close(actual,expected,check_stride=True)
            assert actual.storage_offset()==9
            assert torch._C._is_alias_of(actual,x)
            print(grad,dynamic,src,dst,count.frame_count)
