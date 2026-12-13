"""Hash compiled outputs and gradients, then compare each against eager BF16 and FP32."""
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evaluate as ev
import torch


def run(model, x, y, weights):
    out = model(x,y)
    return (*out, *torch.autograd.grad(out, (x,y), weights))


def digest(x):
    raw = x.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def compare(values, refs):
    result = []
    for x, ref in zip(values,refs,strict=True):
        a, b = x.detach().float(), ref.detach().float()
        d = (a-b).abs()
        result.append(dict(max_abs=float(d.max()), rmse=float(d.square().mean().sqrt()),
                           mismatches=int((~torch.isclose(a,b,rtol=.02,atol=.02)).sum())))
    return result

for fn in (ev.w.xsa_unsqueeze, ev.w.xsa_expand):
    for seed in (583,584,585):
        torch.manual_seed(seed)
        shapes = [(1,2048,32,64), (1,2048,4,64)]
        args = [torch.randn(s, device=ev.device, dtype=torch.bfloat16, requires_grad=True) for s in shapes]
        eager = fn(*args)
        weights = [torch.randn_like(t) for t in eager]
        eager = (*eager, *torch.autograd.grad(eager,args,weights))
        refs = run(fn, *[x.detach().float().requires_grad_() for x in args], [x.float() for x in weights])
        for x, dim in [(args[0],2),(args[0],3),(args[1],3)]:
            torch._dynamo.mark_dynamic(x,dim)
        torch._dynamo.reset()
        compiled = torch.compile(fn, fullgraph=True)
        actual = run(compiled, *args, weights)
        print(json.dumps(dict(model=fn.__name__,seed=seed,revision=ev.revision,
                              input_hash=[digest(x) for x in args+weights],
                              compiled_hash=[digest(x) for x in actual],
                              eager_hash=[digest(x) for x in eager],
                              vs_eager=compare(actual,eager), vs_fp32=compare(actual,refs),
                              eager_vs_fp32=compare(eager,refs))),flush=True)
