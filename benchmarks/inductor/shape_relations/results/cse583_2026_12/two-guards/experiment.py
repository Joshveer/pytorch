"""Local two-candidate scheduler ablation. Each arm uses the same b5a0aeeb files."""
from pathlib import Path
import sys
import json
import time
import statistics
import zipfile
import difflib
from unittest.mock import patch

device, variant, order, trial = sys.argv[1:]
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
sys.argv = ["evaluate.py", device, "b5a0aeeb", trial]
# Change only the selected scheduler method at import, in an isolated process.
original_read = zipfile.ZipFile.read
def source(self, name, *args, **kwargs):
    data = original_read(self, name, *args, **kwargs)
    if not name.endswith("/scheduler.py") or variant != "joint":
        return data
    old = data.decode()
    start = old.index("    def _fuse_speculatively(")
    end = old.index("    def unfusable_node", start)
    method = old[start:end].replace(
        "        best, best_score, probed = None, 0, False",
        "        best, best_score, probed = None, 0, False\n        candidates = []",
    ).replace(
        "                    if score > best_score:",
        """                    if score:
                        candidates.append((equalities, {node1, node2}))
                    if score > best_score:""",
    ).replace(
        "        if best is None or not guard_equal_symbols(best):",
        """        # Probe one conjunction only for exactly two independent candidates.
        if len(candidates) == 2:
            (left, left_nodes), (right, right_nodes) = candidates
            if (
                len(left) + len(right) <= 4
                and left_nodes.isdisjoint(right_nodes)
                and set(left).union(left.values()).isdisjoint(set(right).union(right.values()))
            ):
                best = {**left, **right}
        if best is None or not guard_equal_symbols(best):""",
    )
    new = old[:start] + method + old[end:]
    assert 'candidates.append((equalities' in new
    Path("joint.patch").write_text("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                 "a/torch/_inductor/scheduler.py", "b/torch/_inductor/scheduler.py")))
    return new.encode()

# Avoid writing the alternate source into the shared measurement directory.
with patch.object(zipfile.ZipFile, "read", source):
    import local_evaluate as ev
    import torch
    from torch._inductor.graph import GraphLowering

torch.manual_seed(583)
def make(shape):
    x = 1 + .005 * torch.randn(shape, device=device)
    for i in (0,1):
        torch._dynamo.mark_dynamic(x, i)
    return x

batches = {}
for left in ("first", "second"):
    shapes = [(1024,257), (23,48)]
    if left == "second":
        shapes.reverse()
    for matches in ("yy","yn","ny","nn"):
        args = []
        for (m,n), match in zip(shapes, matches):
            args.extend([make((m,n)), make((m,n if match=="y" else n+8))])
        batches[left+"-"+matches] = args

graphs = []
def backend(gm, args):
    graphs.append(1)
    return torch._inductor.compile(gm, args)

keys = list(batches)
if order == "second":
    keys = keys[4:] + keys[:4]
if order == "unequal":
    keys = keys[::-1]
with ev.config.patch({"guarded_shape_fusion":variant!="off", "triton.cudagraphs":False}):
    fn = torch.compile(ev.products, backend=backend, fullgraph=True)
    for key in keys:
        args = batches[key]
        ev.sync()
        start = time.perf_counter()
        actual = fn(*args)
        ev.sync()
        elapsed = time.perf_counter()-start
        torch.testing.assert_close(actual, ev.products(*args), atol=2e-4, rtol=2e-4)
        print(json.dumps(dict(name=key, setup=elapsed, graphs=len(graphs))),flush=True)
    before = len(graphs)
    results = {k: [] for k in keys}
    for r in range(12):
        for key in keys[::1 if r%2 else -1]:
            args = batches[key]
            for _ in range(4):
                fn(*args)
            ev.sync()
            start = time.perf_counter()
            for _ in range(32):
                fn(*args)
            ev.sync()
            results[key].append((time.perf_counter()-start)*1e6/32)
    assert before == len(graphs)
    print(json.dumps(dict(device=device,order=order,trial=trial,variant=variant,graphs=len(graphs),
                          samples=results,median={key:statistics.median(v) for key,v in results.items()})))
