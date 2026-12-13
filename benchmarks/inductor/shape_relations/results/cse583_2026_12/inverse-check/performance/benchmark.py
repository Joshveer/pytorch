"""Evaluate split→cat→row maximum with an isolated matcher change per worker."""

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


def install(mode):
    from torch._inductor.fx_passes import post_grad
    from torch.ops import aten

    original = post_grad.is_valid_splitwithsizes_cat
    reductions = {aten.amax.default, aten.amin.default, aten.sum.dim_IntList, aten.sum.default}

    def check(match):
        if not original(match):
            return False
        cat = match.output_node()
        if any(user.op == "output" for user in post_grad._storage_users(cat)):
            return False
        return post_grad.same_tensor_meta(
            cat,
            match.kwargs["input_"],
            skip_storage_offset=not post_grad._depends_on_storage_offset(cat),
            skip_strides=mode == "reduced" and all(user.target in reductions for user in cat.users),
        )

    entries = [
        entry for group in post_grad.pass_patterns[2].patterns.values()
        for entry in group if entry.extra_check is original
    ]
    assert entries
    if mode != "stock":
        for entry in entries:
            entry.extra_check = check


def worker(mode):
    import torch
    from torch._dynamo.utils import counters
    from torch._inductor.utils import run_and_get_code

    torch.set_num_threads(1)
    install(mode)

    def fn(x):
        return torch.cat(x.split([512, 512], 1), 1).amax(-1)

    torch.manual_seed(583)
    cases = [
        ("transpose", torch.randn(1024, 512).T),
        ("offset", torch.randn(513, 1024)[1:]),
        ("plain", torch.randn(512, 1024)),
    ]
    for label, x in cases:
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        out, code = run_and_get_code(compiled, x)
        torch.testing.assert_close(out, fn(x), rtol=0, atol=0)
        text = "\n".join(code)
        Path(f"{mode}-{label}.txt").write_text(text)
        matches = counters["inductor"]["pattern_matcher_count"]
        print(json.dumps([label, matches, text.count("= empty_strided_cpu(")]), flush=True)
        for command in sys.stdin:
            if command.strip() == "next":
                break
            for _ in range(5):
                compiled(x)
            start = time.perf_counter_ns()
            for _ in range(50):
                compiled(x)
            print((time.perf_counter_ns() - start) / 50000, flush=True)


def compare(mode):
    processes = []
    try:
        for variant in ("stock", mode):
            processes.append(subprocess.Popen(
                [sys.executable, __file__, "worker", variant],
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env=dict(os.environ, TORCHINDUCTOR_CACHE_DIR=tempfile.mkdtemp()),
            ))
        for _ in range(3):
            info = [json.loads(p.stdout.readline()) for p in processes]
            assert info[0][0] == info[1][0]
            pairs = []
            for k in range(20):
                pair = [0, 0]
                for i in [k % 2, 1 - k % 2]:
                    print("go", file=processes[i].stdin, flush=True)
                    pair[i] = float(processes[i].stdout.readline())
                pairs.append(pair)
            print(json.dumps(dict(
                info=info,
                samples=pairs,
                medians=[statistics.median(v) for v in zip(*pairs)],
                slowdown=statistics.quantiles([b / a for a, b in pairs]),
            )), flush=True)
            for p in processes:
                print("next", file=p.stdin, flush=True)
        for p in processes:
            assert p.wait() == 0
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] in ("fixed", "reduced"):
        compare(sys.argv[1])
    else:
        sys.exit("Usage: python benchmark.py fixed|reduced")
