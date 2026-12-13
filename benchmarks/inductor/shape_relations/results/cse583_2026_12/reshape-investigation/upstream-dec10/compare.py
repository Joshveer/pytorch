"""Run from workspace root with the upstream-dec10 interpreter. No installed files changed."""
import difflib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
work = Path(os.environ.get("RESHAPE_SCRATCH", out / "scratch"))
site = Path(sys.prefix) / "lib/python3.13/site-packages"
shapes = {
    "large": ((40, 84, 256), (5, 8, 12, 7)),
    "small": ((8, 15, 32), (2, 3, 4, 5)),
    "reverse": ((5, 8, 12, 7, 256), (40, 84)),
    "control": ((40, 84, 256), (5, 8, 84)),
    "rank5": ((40, 84, 256), (5, 8, 3, 4, 7)),
    "cross": ((42, 120, 128), (5, 7, 12, 12)),
}


def generate(variant):
    if variant == "nightly":
        return
    assert variant == "expand"
    sources = {"torch._refs": "torch/_refs/__init__.py"}
    patches = []
    for name, path in sources.items():
        old = (site/path).read_text()
        if name == "torch._refs":
            marker = "    # Handles general case: a 1+D tensor reshaped into a distinct 1+D shape"
            assert old.count(marker) == 1
            new = old.replace(marker, '''    # Retain target-based strides when all dimensions are nondegenerate.
    if (
        a.ndim == 2
        and len(shape) > a.ndim
        and builtins.any(isinstance(s, torch.SymInt) for s in shape)
        and is_contiguous_or_false(a)
    ):
        from torch.fx.experimental.symbolic_shapes import statically_known_true

        if builtins.all(statically_known_true(s > 1) for s in (*a.shape, *shape)):
            return torch.as_strided(a, shape, utils.make_contiguous_strides_for(shape))

''' + marker)
        patches.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "a/"+path, "b/"+path))
        target = work / variant / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new)
    if patches:
        (out / (variant + ".patch")).write_text("".join(patches))
    class Overlay(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname in sources:
                hook = sources[fullname]
                kwargs = {}
                if hook.endswith('__init__.py'):
                    kwargs['submodule_search_locations'] = [str((site / hook).parent)]
                return importlib.util.spec_from_file_location(fullname, work / variant / hook, **kwargs)
    sys.meta_path.insert(0, Overlay())


def worker(variant, names):
    generate(variant)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(work / ("cache-" + variant))
    import torch
    from torch._inductor.utils import run_and_get_code
    import torch._refs
    import torch._inductor.scheduler
    assert torch.version.git_version == "6cde747d96b3423596104a501758e98906c2521b"
    assert Path(torch._inductor.scheduler.__file__).resolve().is_relative_to(site)
    assert Path(torch._refs.__file__).resolve().is_relative_to(site if variant == "nightly" else work)
    (out / f"{variant}-version.json").write_text(json.dumps(dict(
        version=torch.__version__, revision=torch.version.git_version,
        refs=str(Path(torch._refs.__file__).relative_to(site if variant == "nightly" else work)),
        device=torch.backends.mps.is_available(), torch_native=Path(torch._C.__file__).name), indent=2))
    def fn(x, y):
        return x.amax(-1).reshape(y.shape) + y
    for name in names:
        torch.manual_seed(583)
        x, y = [torch.randn(s, device="mps") for s in shapes[name]]
        for tensor in (x,y):
            for dim in range(tensor.ndim):
                torch._dynamo.mark_dynamic(tensor, dim)
        torch._dynamo.reset()
        compiled = torch.compile(fn, fullgraph=True)
        actual, code = run_and_get_code(compiled, x, y)
        torch.testing.assert_close(actual, fn(x,y), check_stride=True)
        src = '\n'.join(code)
        (out / f"{variant}-{name}.txt").write_text(src)
        print(json.dumps([name, src.count("= async_compile.metal(")]), flush=True)
        for line in sys.stdin:
            if line.strip() == "next":
                break
            for _ in range(4):
                compiled(x,y)
            torch.mps.synchronize()
            calls = int(line)
            start = time.perf_counter()
            for _ in range(calls):
                compiled(x,y)
            torch.mps.synchronize()
            print((time.perf_counter()-start)*1e6/calls, flush=True)


def compare(variants, names, label):
    procs = {v: subprocess.Popen([sys.executable, __file__, "worker", v, *names], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True) for v in variants}
    try:
        for name in names:
            counts = {v: json.loads(p.stdout.readline()) for v,p in procs.items()}
            print(counts, flush=True)
            samples = []
            rng = random.Random(583)
            for _ in range(10):
                rng.shuffle(variants)
                for i in range(len(variants)):
                    row = {}
                    for v in variants[i:]+variants[:i]:
                        p = procs[v]
                        print(32, file=p.stdin, flush=True)
                        row[v] = float(p.stdout.readline())
                    samples.append(row)
            for p in procs.values():
                print("next", file=p.stdin, flush=True)
            result = dict(name=name, counts=counts, samples=samples,
                          median_us={v:statistics.median(s[v] for s in samples) for v in variants},
                          paired_speedup={v:statistics.quantiles([s["nightly"]/s[v] for s in samples], n=4) for v in variants})
            (out / f"{label}-{name}.json").write_text(json.dumps(result,indent=2))
            print(result["median_us"], result["paired_speedup"], flush=True)
        for p in procs.values():
            assert p.wait() == 0
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], sys.argv[3:])
    else:
        compare(sys.argv[2].split(","),sys.argv[3:],sys.argv[1])
