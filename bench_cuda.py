#!/usr/bin/env python3
"""Benchmark inductor-symbolic-extent-equality (00d9dbfb) against the installed PyTorch.

    pip install --pre "torch==2.17.0.dev20261222+cu132" numpy \
        --index-url https://download.pytorch.org/whl/nightly/cu132
    python bench_cuda.py

"main" is the installed nightly. "branch" is the same install with the branch's
changes to simd.py and scheduler.py applied in memory; site-packages is never
modified. Each run is a fresh process with an empty compile cache, in the order
main, branch, branch, main, main, branch. Use an otherwise idle GPU.

Writes bench_results/<gpu>.md (a table for the PR) and bench_results/<gpu>.json.
"""
import argparse, json, os, platform, re, statistics, subprocess, sys, tempfile, time

NORM_SIZES = {"S": (2, 32, 128), "M": (2, 512, 512), "L": (2, 2048, 2048)}
# name -> (workload, size or dtype). Controls should not change.
CASES = {f"{n} + head split ({s})": (n, s) for n in ("softmax", "layernorm", "rmsnorm") for s in NORM_SIZES}
CASES |= {
    "XSA unsqueeze, fp32": ("xsa_unsqueeze", "float32"),
    "XSA unsqueeze, bf16": ("xsa_unsqueeze", "bfloat16"),
    "XSA expand, fp32": ("xsa_expand", "float32"),
    "XSA expand, bf16": ("xsa_expand", "bfloat16"),
    "GroupNorm + SiLU": ("groupnorm", None),
    "softmax, no split (control)": ("softmax_nosplit", "M"),
}
MODES = ("inference", "training")

PATCH = r'''
diff --git a/torch/_inductor/codegen/simd.py b/torch/_inductor/codegen/simd.py
index e1b3309a..b3e397e2 100644
--- a/torch/_inductor/codegen/simd.py
+++ b/torch/_inductor/codegen/simd.py
@@ -3712,7 +3712,13 @@ class SIMDScheduling(BaseScheduling):
                     f"got {rnumel1} and {rnumel2}"
                 )
             ordinary_fusion = False
-            if numel1 == numel2 * rnumel2:
+            # Dynamic shapes can write equal extents differently, e.g. C and
+            # 8*(C//8) when C is known to be divisible by 8.
+            if numel1 == numel2 * rnumel2 or (
+                not node1.is_template()
+                and not node2.is_template()
+                and V.graph.sizevars.statically_known_equals(numel1, numel2 * rnumel2)
+            ):
                 ordinary_fusion = all(
                     SIMDKernel.is_compatible((numel2, rnumel2), n.get_ranges())
                     for n in node1.get_nodes()
@@ -3927,8 +3933,16 @@ class SIMDScheduling(BaseScheduling):
 
         def fits_in_main_body(n):
             _, (node_numel, node_rnumel) = n.group
-            return (node_numel == numel and node_rnumel == rnumel) or (
+            if (node_numel == numel and node_rnumel == rnumel) or (
                 node_numel == numel * rnumel and node_rnumel == 1
+            ):
+                return True
+            # can_fuse also accepts provably equal extents that are written
+            # differently. A node over just numel belongs outside the reduction.
+            return (
+                node_rnumel == 1
+                and node_numel != numel
+                and V.graph.sizevars.statically_known_equals(node_numel, numel * rnumel)
             )
 
         def fits_outside_reduction(n):
diff --git a/torch/_inductor/scheduler.py b/torch/_inductor/scheduler.py
index 81d654c4..ae457575 100644
--- a/torch/_inductor/scheduler.py
+++ b/torch/_inductor/scheduler.py
@@ -12341,11 +12341,34 @@ class Scheduler:
 
     @staticmethod
     def _same_index_with_prefix_size(read: MemoryDep, write: MemoryDep) -> bool:
-        return (
-            read.index == write.index
-            and len(read.size) >= len(write.size)
-            and read.size[: len(write.size)] == write.size
-        )
+        if len(read.size) < len(write.size):
+            return False
+        read_size = read.size[: len(write.size)]
+        if read.index == write.index and read_size == write.size:
+            return True
+        # Equal sizes and strides can be written differently, e.g. 4*(s0//4) and
+        # s0 when s0 is known to be divisible by 4. Only size symbols allow this.
+        loop_vars = OrderedSet(read.var_names)
+        if read.var_names != write.var_names or not (
+            read.index.free_symbols | write.index.free_symbols
+        ).difference(loop_vars):
+            return False
+        sizevars = V.graph.sizevars
+        if not sizevars.statically_known_list_equals(read_size, write.size):
+            return False
+        # Compare stride by stride: ShapeEnv knows nothing about loop variables,
+        # so it cannot relate e.g. d0*Max(1, s0//4) and d0*(s0//4) as a whole.
+        read_index, write_index = sympy.expand(read.index), sympy.expand(write.index)
+        for var in read.var_names:
+            read_stride, write_stride = read_index.coeff(var), write_index.coeff(var)
+            if (read_stride.free_symbols | write_stride.free_symbols) & loop_vars:
+                return False
+            if not sizevars.statically_known_equals(read_stride, write_stride):
+                return False
+            read_index -= read_stride * var
+            write_index -= write_stride * var
+        # What is left is the offset and any nonlinear use of the loop variables.
+        return sizevars.statically_known_equals(read_index, write_index)
 
     # StarDep doesn't match MemoryDep, and indirect indexing is not fusible.
     def fusable_read_and_write(self, read: Dep, write: MemoryDep) -> bool:
'''


def patched_sources(root):
    """Apply PATCH to the installed files; every hunk must match exactly once."""
    out = {}
    for part in re.split(r"^diff --git .*\n", PATCH.strip("\n") + "\n", flags=re.M)[1:]:
        path = re.search(r"^\+\+\+ b/torch/(\S+)", part, re.M)[1]
        with open(os.path.join(root, path)) as f:
            src = f.read()
        for hunk in re.split(r"^@@ .*\n", part, flags=re.M)[1:]:
            lines = [l if l else " " for l in hunk.splitlines()]
            old = "".join(l[1:] + "\n" for l in lines if l[0] in " -")
            new = "".join(l[1:] + "\n" for l in lines if l[0] in " +")
            if src.count(old) != 1:
                sys.exit(f"Branch patch does not apply to {path}. Install torch==2.17.0.dev20261222.")
            src = src.replace(old, new)
        out["torch." + path[:-3].replace("/", ".")] = (os.path.join(root, path), src)
    return out


def install_patch():
    import importlib.abc, importlib.util

    root = importlib.util.find_spec("torch").submodule_search_locations[0]
    sources = patched_sources(root)
    loaded = set()

    class Loader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            path, src = sources[module.__name__]
            module.__file__ = path
            exec(compile(src, path, "exec"), module.__dict__)
            loaded.add(module.__name__)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name in sources:
                return importlib.util.spec_from_loader(name, Loader(), origin=sources[name][0])

    sys.meta_path.insert(0, Finder())
    return set(sources), loaded


# ---------------------------------------------------------------- worker

def make_workload(kind, arg, device):
    """Returns fn, make_inputs(second_shape), dynamic dims for each input."""
    import torch, torch.nn.functional as F

    def randn(*shape, dtype=torch.float32):
        return torch.randn(*shape, device=device, dtype=dtype)

    norms = {
        "softmax": lambda x: x.softmax(-1),
        "layernorm": lambda x: F.layer_norm(x, x.shape[-1:]),
        "rmsnorm": lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6),
    }
    if kind in norms:
        def fn(x):
            B, T, C = x.shape
            return (norms[kind](x).view(B, T, 8, C // 8) * 2,)
        B, T, C = NORM_SIZES[arg]
        return fn, lambda second: (randn(B + second, T + 16 * second, C + 64 * second),), [(0, 1, 2)]
    if kind == "softmax_nosplit":
        B, T, C = NORM_SIZES[arg]
        return (lambda x: (x.softmax(-1) * 2,)), lambda second: (randn(B + second, T + 16 * second, C + 64 * second),), [(0, 1, 2)]
    if kind == "groupnorm":
        return (lambda x: (F.silu(F.group_norm(x, 4)),)), lambda second: (randn(4 + second, 64 + 16 * second, 32, 32),), [(0, 1, 2, 3)]

    dtype = getattr(torch, arg)

    # Both variants are from https://github.com/pytorch/pytorch/issues/181108
    def xsa_unsqueeze(output, xv):
        head_dim, n_kv, n_heads = xv.shape[-1], xv.shape[2], output.shape[2]
        torch._check(output.shape[3] == head_dim)
        torch._check(n_heads % n_kv == 0)
        vn = F.normalize(xv, dim=-1, eps=1e-6).unsqueeze(3)
        y = output.view(*output.shape[:2], n_kv, n_heads // n_kv, head_dim)
        ps = (y * vn).sum(dim=-1, keepdim=True)
        cos_sim = ps.squeeze(-1).abs()
        proj_frac = cos_sim / y.norm(dim=-1).clamp(min=1e-6)
        return (y - ps * vn).view_as(output), cos_sim, proj_frac

    def xsa_expand(output, xv):
        B, T, Hq, D = output.shape
        Hkv = xv.shape[2]
        torch._check(xv.shape[3] == D)
        torch._check(Hq % Hkv == 0)
        gs = Hq // Hkv
        v_exp = xv[:, :, :, None, :].expand(B, T, Hkv, gs, D).reshape(B, T, Hq, D)
        vn = F.normalize(v_exp, p=2, dim=-1, eps=1e-6)
        coeff = (output * vn).sum(dim=-1, keepdim=True)
        cos_sim = coeff.squeeze(-1).view(B, T, Hkv, gs).abs()
        proj_frac = cos_sim / output.view(B, T, Hkv, gs, D).norm(dim=-1).clamp(min=1e-6)
        return output - coeff * vn, cos_sim, proj_frac

    def make(second):
        heads, dim = 32 + 8 * second, 64 + 16 * second
        return randn(1, 2048, heads, dim, dtype=dtype), randn(1, 2048, 4, dim, dtype=dtype)

    return {"xsa_unsqueeze": xsa_unsqueeze, "xsa_expand": xsa_expand}[kind], make, [(2, 3), (3,)]


def worker(args):
    expected, loaded = install_patch() if args.worker == "branch" else (set(), set())
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    from torch._inductor import metrics
    from torch._inductor.graph import GraphLowering

    device = args.device
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device, lambda: None)

    def rel_error(actual, expect):
        return max(
            ((a.double() - e.double()).norm() / e.double().norm().clamp(min=1e-12)).item()
            for a, e in zip(tuple(t.cpu() for t in actual), tuple(t.cpu() for t in expect), strict=True)
        )

    def measure(name, dynamic, mode):
        torch._dynamo.reset()
        torch.manual_seed(0)
        fn, make, dyn = make_workload(*CASES[name], device)
        train = mode == "training"
        compiled = torch.compile(fn, fullgraph=True)

        def step(f, inputs, grads):
            out = f(*inputs)
            return (*out, *torch.autograd.grad(out, inputs, grads)) if train else out

        def setup(second):
            inputs = tuple(x.requires_grad_(train) for x in make(second))
            expect = fn(*inputs)
            grads = tuple(torch.randn_like(o) for o in expect)
            return inputs, grads, step(fn, inputs, grads)

        inputs, grads, expect = setup(0)
        if dynamic:
            for x, dims in zip(inputs, dyn, strict=True):
                torch._dynamo.mark_dynamic(x, dims)
        # Inductor calls save_output_code once per compiled graph (forward, then
        # backward). Its counter works however the wrapper stores its kernels.
        totals = [metrics.generated_kernel_count]
        GraphLowering.save_output_code = staticmethod(lambda code: totals.append(metrics.generated_kernel_count))
        sync()
        start = time.perf_counter()
        actual = step(compiled, inputs, grads)
        sync()
        first_call = time.perf_counter() - start
        kernels = [b - a for a, b in zip(totals, totals[1:])]
        if len(kernels) != (2 if train else 1) or min(kernels) < 1:
            raise RuntimeError(f"unexpected kernel counts per graph: {kernels}")
        error = rel_error([t.detach() for t in actual], [t.detach() for t in expect])
        del actual
        result = {"case": name, "dynamic": dynamic, "mode": mode, "kernels": kernels, "first_call_s": first_call}
        with torch.compiler.set_stance("fail_on_recompile"):
            if dynamic:  # the same compiled code must be right at another shape
                inputs2, grads2, expect2 = setup(1)
                actual2 = step(compiled, inputs2, grads2)
                error = max(error, rel_error([t.detach() for t in actual2], [t.detach() for t in expect2]))
                del inputs2, grads2, expect2, actual2
            result["error"] = error

            def block(n):
                sync()
                start = time.perf_counter()
                for _ in range(n):
                    step(compiled, inputs, grads)
                sync()
                return (time.perf_counter() - start) / n

            for _ in range(3):
                per_call = block(12)
            calls = min(2000, max(12, int(args.block_ms / 1000 / per_call)))
            block(calls)
            result["us"] = statistics.median(block(calls) for _ in range(args.blocks)) * 1e6
        return result

    results = []
    for name in args.cases:
        for dynamic in ((False, True) if args.static else (True,)):
            for mode in MODES:
                try:
                    r = measure(name, dynamic, mode)
                except Exception as e:
                    r = {"case": name, "dynamic": dynamic, "mode": mode, "failed": f"{type(e).__name__}: {e}"[:500]}
                results.append(r)
                shape = "dynamic" if dynamic else "static"
                status = r.get("failed") or f"{r['us']:.1f} us, kernels {r['kernels']}, error {r['error']:.1e}"
                print(f"  {args.worker:6} {shape:7} {mode:9} {name}: {status}", flush=True)
    if loaded != expected:
        sys.exit(f"Branch patch was not used: loaded {loaded}, expected {expected}")
    gpu = torch.cuda.get_device_name() if device == "cuda" else f"{device} ({platform.machine()})"
    env = {"gpu": gpu, "torch": torch.__version__, "torch_commit": torch.version.git_version, "cuda": torch.version.cuda}
    with open(args.out, "w") as f:
        json.dump({"env": env, "results": results}, f)


# ---------------------------------------------------------------- driver

def report(env, runs, args):
    """runs: list of (variant, results) in execution order; consecutive runs form pairs."""
    key = lambda r: (r["case"], r["dynamic"], r["mode"])
    tables = [(variant, {key(r): r for r in results}) for variant, results in runs]
    pairs = [dict(tables[i:i + 2]) for i in range(0, len(tables), 2)]
    fp = lambda k: "+".join(map(str, k)) if k else "?"
    lines = [
        f"{env['gpu']}, PyTorch {env['torch']}, CUDA {env['cuda']}. Dynamic shapes; µs per call.",
        f"Each time is the median of {args.blocks} warm blocks per process, then of {len(pairs)} processes. "
        "Speedup is main / branch: the median of the paired ratios, with their range.",
        "",
        "| Workload | Mode | Kernels main → branch (static) | main µs | branch µs | static µs | Speedup (range) |",
        "|---|---|---|---|---|---|---|",
    ]
    slower, problems = [], []
    for name in args.cases:
        for mode in MODES:
            k, ks = (name, True, mode), (name, False, mode)
            for variant, t in tables:
                for kk in (k, ks):
                    if kk in t and "failed" in t[kk]:
                        problems.append(f"{name}, {mode}, {variant}, {'dynamic' if kk[1] else 'static'}: {t[kk]['failed']}")
            if any("failed" in p[v][k] for p in pairs for v in ("main", "branch")):
                lines.append(f"| {name} | {mode} | failed | | | | |")
                continue
            med = lambda v: statistics.median(p[v][k]["us"] for p in pairs)
            first = pairs[0]
            static = [t[ks] for _, t in tables if ks in t and "failed" not in t[ks]]
            static_us = f"{statistics.median(s['us'] for s in static):.1f}" if static else "-"
            static_k = fp(static[0]["kernels"]) if static else "-"
            ratios = sorted(p["main"][k]["us"] / p["branch"][k]["us"] for p in pairs)
            lines.append(
                f"| {name} | {mode} | {fp(first['main'][k]['kernels'])} → {fp(first['branch'][k]['kernels'])} ({static_k}) "
                f"| {med('main'):.1f} | {med('branch'):.1f} | {static_us} "
                f"| {statistics.median(ratios):.2f}× ({ratios[0]:.2f}–{ratios[-1]:.2f}) |"
            )
            if ratios[-1] < 0.97:
                slower.append(f"{name}, {mode}: {statistics.median(ratios):.2f}×")
            err = {v: max(p[v][k]["error"] for p in pairs) for v in ("main", "branch")}
            limit = 5e-2 if "bf16" in name else 1e-3
            if not err["branch"] <= limit:
                same = err["main"] == err["main"] and err["branch"] <= 1.1 * err["main"]
                problems.append(
                    f"{name}, {mode}: branch differs from eager by {err['branch']:.1e} (main: {err['main']:.1e})"
                    + (", so not caused by the branch" if same else " **WORSE THAN MAIN**")
                )
    if len(pairs) < 3:
        lines += ["", f"Only {len(pairs)} pair(s): too few to judge small differences."]
    lines += ["", "**Slower on the branch in every pair (by more than 3%):** " + ("; ".join(slower) or "none")]
    lines += ["", "**Failures or mismatches with eager:** " + ("; ".join(dict.fromkeys(problems)) or "none")]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=int, default=3, help="main/branch process pairs (default 3)")
    p.add_argument("--only", default="", help="run cases whose name contains this, e.g. --only XSA")
    p.add_argument("--blocks", type=int, default=22, help="timed blocks per case")
    p.add_argument("--block-ms", type=float, default=20, help="target length of a block")
    p.add_argument("--device", default="cuda", choices=("cuda", "mps"))
    p.add_argument("--out-dir", default="bench_results")
    p.add_argument("--worker", choices=("main", "branch"), help=argparse.SUPPRESS)
    p.add_argument("--static", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--out", help=argparse.SUPPRESS)
    args = p.parse_args()
    args.cases = [c for c in CASES if args.only.lower() in c.lower()]
    if not args.cases:
        p.error("--only matches nothing. Cases: " + "; ".join(CASES))
    if args.pairs < 1 or args.blocks < 1:
        p.error("--pairs and --blocks must be at least 1")
    if args.worker:
        return worker(args)

    check = "import sys, torch; sys.exit(not torch.cuda.is_available())"
    if args.device == "cuda" and subprocess.run([sys.executable, "-c", check]).returncode:
        sys.exit("PyTorch cannot see a CUDA GPU here. On a cluster, run this inside a GPU job.")

    order = [v for i in range(args.pairs) for v in (("main", "branch") if i % 2 == 0 else ("branch", "main"))]
    runs, env, start = [], None, time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    for i, variant in enumerate(order):
        print(f"[{i + 1}/{len(order)}] {variant} ({(time.time() - start) / 60:.1f} min elapsed)", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.json")
            # Static shapes do not reach the changed code, so time them on main only.
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", variant, "--out", out, "--only", args.only,
                   "--device", args.device, "--blocks", str(args.blocks), "--block-ms", str(args.block_ms)]
            cmd += ["--static"] if variant == "main" else []
            cache = {"TORCHINDUCTOR_CACHE_DIR": os.path.join(tmp, "cache"), "TRITON_CACHE_DIR": os.path.join(tmp, "triton")}
            subprocess.run(cmd, check=True, env={**os.environ, **cache})
            with open(out) as f:
                data = json.load(f)
        env = data["env"]
        runs.append((variant, data["results"]))
        base = os.path.join(args.out_dir, re.sub(r"\W+", "-", env["gpu"]).strip("-"))
        with open(base + ".json", "w") as f:
            json.dump({"env": env, "runs": runs}, f, indent=1)
    text = report(env, runs, args)
    with open(base + ".md", "w") as f:
        f.write(text)
    print(f"\n{text}\nSaved {base}.md and {base}.json")


if __name__ == "__main__":
    main()
