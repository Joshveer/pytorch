"""Compare the complete set of changed Inductor modules on a fixed native runtime."""
import importlib.abc
import importlib.util
import json
from pathlib import Path
import re
import statistics
import sys
import time
import traceback
from unittest.mock import patch
import zipfile

device, revision, repeat = sys.argv[1:4]
archive = zipfile.ZipFile(Path(__file__).with_name("compiler.zip"))
modules = {f[9:-3].replace("/", "."): f for f in archive.namelist() if f.startswith(revision + "/")}
loaded = set()


class Compiler(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname in modules:
            return importlib.util.spec_from_loader(fullname, self)
        if fullname == "torch._inductor.fx_passes.shape_relation_fusion":
            raise ModuleNotFoundError(fullname)

    def exec_module(self, module):
        name = module.__name__
        path = Path(__file__).parent / "sources" / modules[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(modules[name]))
        module.__file__ = str(path.resolve())
        loaded.add(name)
        exec(compile(path.read_bytes(), module.__file__, "exec"), module.__dict__)


sys.meta_path.insert(0, Compiler())
import torch
from torch._inductor import config, scheduler
from torch._inductor.graph import GraphLowering
import torch.nn.functional as F
import workloads as w

assert "torch._inductor.scheduler" in loaded
assert hasattr(config, "guarded_shape_fusion") == (revision == "7d193ca6")
if device == "cuda":
    assert torch.version.git_version.startswith("7d193ca6")
    torch.backends.cuda.matmul.allow_tf32 = False
sync = getattr(torch, device).synchronize


def group(x, weight, bias):
    return F.silu(F.group_norm(x, 4, weight, bias))


def products(a, b, c, d):
    return b * (a.prod(-1, keepdim=True) + .1), d * (c.prod(-1, keepdim=True) + .1)


def scan(x, shape):
    row = x.sum(-1).unsqueeze(-1)
    values, _ = row.expand(-1, -1, shape.size(0)).cummax(-1)
    return values.select(-1, -1).sin()


def linear(x, *weights):
    return tuple(F.linear(x, weight) for weight in weights)


def cases():
    for label, t, c in [('small', 32, 128), ('medium', 512, 512), ('large', 2048, 2048)]:
        for fn in (w.softmax_split, w.rmsnorm_split, w.layernorm_split):
            shapes = [(2, t, c)]
            if fn == w.rmsnorm_split:
                shapes.append((c // 8,))
            yield fn.__name__ + '-' + label, fn, shapes
    yield 'control', w.no_split, [(2, 512, 512)]
    yield 'groupnorm-silu', group, [(4, 64, 32, 32), (64,), (64,)]
    yield 'reshape', lambda x, y: x.amax(-1).reshape(y.shape) + y, [(40, 84, 256), (5, 8, 12, 7)]
    for fn in (w.xsa_unsqueeze, w.xsa_expand):
        for typ in ('fp32', 'bf16'):
            yield fn.__name__ + '-' + typ, fn, [(1, 2048, 32, 64), (1, 2048, 4, 64)]
    for width in (256, 192):
        yield 'amax-' + str(width), lambda x, y: y * (x.amax(-1, keepdim=True) + .1), [(1024, 256), (1024, width)]
    yield 'stats-mixed', w.stats_from_other, [(4096, 512), (4096, 512)]
    for i in (0, 1):
        shapes = [(1024, 257)] * 2 + [(23, 48)] * 2
        yield 'products-' + str(i), products, shapes[::-1] if i else shapes
    yield 'linear-opt-in', linear, [(128, 128)] * 6
    yield 'broadcast-scan', scan, [(128, 128, 32), (64,)]


def check(actual, ref, tol):
    diffs = []
    for a, b in zip(actual, ref, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        diff = (a.detach().float() - b.detach().float()).abs()
        diffs.append([int((~torch.isclose(a, b, atol=tol, rtol=tol)).sum()), float(diff.max())])
    return diffs


def run(label, fn, shapes, dynamic, measure=None):
    torch._dynamo.reset()
    torch.manual_seed(583)
    xsa = label.startswith("xsa")
    train = xsa or fn == group
    bf = label.endswith('bf16')
    tol = .02 if bf else .0002

    def inputs(sizes):
        args = []
        for i, shape in enumerate(sizes):
            x = torch.randn(shape, device=device, dtype=torch.bfloat16 if bf else torch.float32)
            if fn == products:
                x = 1 + .005 * x
            if dynamic:
                dims = range(x.ndim)
                if xsa:
                    dims = (2, 3) if i == 0 else (3,)
                elif label.startswith('amax'):
                    dims = (1,)
                for dim in dims:
                    torch._dynamo.mark_dynamic(x, dim)
            args.append(x.requires_grad_(train))
        return args

    args = inputs(shapes)
    def outputs(model, batch):
        result = model(*batch)
        return result if isinstance(result, tuple) else (result,)

    expected = outputs(fn, args)
    weights = tuple(torch.randn_like(x) for x in expected) if train else ()
    gradients = torch.autograd.grad(expected, args, weights) if train else ()
    graphs = []
    def backend(gm, example):
        graphs.append(1)
        return torch._inductor.compile(gm, example)

    def step(batch):
        out = outputs(compiled, batch)
        return out, torch.autograd.grad(out, batch, weights) if train else ()

    codes = []
    options = {"triton.cudagraphs": False}
    if fn == linear:
        opt = {"guarded_batching": True} if revision == '7d193ca6' else {}
        options["post_grad_fusion_options"] = {"batch_linear_post_grad": opt}
    with config.patch(options), patch.object(GraphLowering, "save_output_code", codes.append):
        sync()
        start = time.perf_counter()
        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=None if dynamic else False)
        actual, grad = step(args)
        sync()
        cold = time.perf_counter() - start
        checks = check(actual, expected, tol)
        gchecks = check(grad, gradients, tol)
        counts = [len(re.findall(r"(?m)^\w+\s*=\s*async_compile\.(?:metal|triton)\(", code)) for code in codes]
        if measure:
            assert all(n == 0 for n, _ in checks + gchecks)
            launches = [len(re.findall(r"^[ \t]*generated_kernel_\d+\(", code, re.MULTILINE)) for code in codes]
            return measure(step, args, counts, launches)
        for _ in range(6):
            step(args)
        samples = []
        for _ in range(11):
            sync()
            start = time.perf_counter()
            for _ in range(12):
                step(args)
            sync()
            samples.append((time.perf_counter() - start) * 1e6 / 12)
        transitions = []
        if dynamic and fn in (products, w.stats_from_other):
            for e, f in [(True, False), (False, True), (False, False), (True, True)] if fn == products else [(False, True), (True, True)]:
                changed = list(shapes)
                for j, match in enumerate((e, f)[:len(shapes)//2]):
                    if not match:
                        rows, cols = changed[2*j+1]
                        changed[2*j+1] = (rows, cols + 8)
                batch = inputs(changed)
                sync()
                start = time.perf_counter()
                res = outputs(compiled, batch)
                sync()
                transitions.append([len(graphs), time.perf_counter() - start])
                checks.extend(check(res, outputs(fn, batch), tol))
        return dict(us=statistics.median(samples), samples=samples, first_s=cold, kernels=counts,
                    graphs=len(graphs), transitions=transitions, outputs=checks, gradients=gchecks,
                    correct=all(n == 0 for n, _ in checks + gchecks))


if __name__ == "__main__":
    for label, fn, shapes in cases():
        for dynamic in (True, False):
            row = dict(name=label, dynamic=dynamic, revision=revision, device=device, repeat=repeat,
                       native=torch.version.git_version, shapes=shapes)
            try:
                row.update(run(label, fn, shapes, dynamic))
            except Exception as err:
                traceback.print_exc()
                row["error"] = str(err)[:400]
            row["loaded"] = sorted(loaded)
            print(json.dumps(row), flush=True)
