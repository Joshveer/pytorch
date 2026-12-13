"""Check wrong values when a second legal reshape crosses the old dimensions."""
import json
import os
import sys
from compare import generate, work, out, shapes

variant = sys.argv[1]
generate(variant)
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(work / ("stream-" + variant))
import torch
from torch._inductor.graph import GraphLowering
from unittest.mock import patch

torch.manual_seed(583)
cases = []
for training in [False, True]:
    for op in ["amax", "sum", "mean"]:
        def fn(x,y):
            return getattr(x,op)(-1).reshape(y.shape) + y
        torch._dynamo.reset()
        count = []
        def backend(gm, args):
            count.append(1)
            return torch._inductor.compile(gm, args)
        compiled = torch.compile(fn, fullgraph=True, backend=backend)
        codes = []
        for name in ("large", "small", "cross", "large"):
            args = [torch.randn(s, device="mps",requires_grad=training) for s in shapes[name]]
            for t in args:
                for dim in range(t.ndim):
                    torch._dynamo.mark_dynamic(t,dim)
            expected = fn(*args)
            with patch.object(GraphLowering, "save_output_code", codes.append):
                actual = compiled(*args)
            check = torch.isclose(actual,expected,atol=2e-4,rtol=2e-4)
            record = dict(name=name, op=op, training=training, graphs=len(count),
                          stride=actual.stride(), eager_stride=expected.stride(),
                          incorrect=(~check).sum().item(), elements=expected.numel(),
                          maxabs=(actual-expected).abs().max().item())
            print(record,flush=True)
            cases.append(record)
            if record["incorrect"] or actual.stride()!=expected.stride():
                break
        if op == "amax":
            (out / f"{variant}-train{training}-stream.txt").write_text("\n".join(codes))
(out / f"{variant}-stream.json").write_text(json.dumps(cases,indent=2))
