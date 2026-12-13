"""Find the first compilation stage that breaks eager parity after a shape change."""
import json
import sys
import torch

def fn(x, y):
    return x.amax(-1).reshape(y.shape) + y

sizes = {'A': ((40,84,256), (5,8,12,7)), 'B': ((8,15,32), (2,3,4,5))}
for device in sys.argv[1:]:
    for backend in ('eager','aot_eager','inductor'):
        for order in ('AB','BA'):
            torch._dynamo.reset()
            torch.manual_seed(583)
            model = torch.compile(fn, fullgraph=True, backend=backend)
            for key in order:
                source,target = sizes[key]
                args = [torch.randn(shape, device=device, requires_grad=True) for shape in (source, target)]
                for x in args:
                    for dim in range(x.ndim):
                        torch._dynamo.mark_dynamic(x, dim)
                row=dict(device=device,backend=backend,order=order,case=key,version=torch.version.git_version)
                try:
                    ref=fn(*args)
                    out=model(*args)
                    row.update(expected=ref.stride(),actual=out.stride(),
                               wrong=int((~torch.isclose(out, ref)).sum().item()),
                               max_abs=float((out-ref).detach().abs().max().item()))
                except Exception as err:
                    row["error"]=str(err)[:300]
                print(json.dumps(row),flush=True)
