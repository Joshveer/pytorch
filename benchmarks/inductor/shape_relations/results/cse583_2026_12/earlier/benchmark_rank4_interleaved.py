"""Alternate warmed Metal workloads. Pass baseline and patched Python executable paths."""

import json
import subprocess
import sys

from benchmark_rank4_reshape import CASES


def worker():
    import time
    import torch
    from torch._inductor import config
    def fn(x, y):
        return x.amax(-1).reshape(y.shape) + y
    with config.patch(force_disable_caches=True):
        for line in sys.stdin:
            cmd = line.strip()
            if cmd in CASES:
                torch._dynamo.reset()
                torch.manual_seed(583)
                a, b, width = CASES[cmd]
                args = (torch.randn(*a, width, device="mps"), torch.randn(*b, device="mps"))
                for t in args:
                    for i in range(t.ndim):
                        torch._dynamo.mark_dynamic(t, i)
                compiled = torch.compile(fn, fullgraph=True)
                torch.testing.assert_close(compiled(*args), fn(*args), check_stride=True)
                for _ in range(24):
                    compiled(*args)
                torch.mps.synchronize()
                print("ok", flush=True)
            else:
                torch.mps.synchronize()
                start = time.perf_counter_ns()
                for _ in range(96):
                    compiled(*args)
                    if cmd == "sync":
                        torch.mps.synchronize()
                torch.mps.synchronize()
                print((time.perf_counter_ns()-start)/96000, flush=True)


def main():
    procs = [subprocess.Popen([x, __file__,"worker"],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) for x in sys.argv[1:]]
    def ask(i, cmd):
        p=procs[i]
        p.stdin.write(cmd+"\n")
        p.stdin.flush()
        return p.stdout.readline().strip()
    data={}
    try:
        for name in CASES:
            for i in (0,1):
                assert ask(i,name)=="ok"
            data[name]={}
            for mode in ("queued","sync"):
                blocks=[]
                for k in range(24):
                    row=[0,0]
                    for i in ((0,1) if k%2==0 else (1,0)):
                        row[i]=float(ask(i,mode))
                    blocks.append(row)
                data[name][mode]=blocks
        print(json.dumps(data))
    finally:
        for p in procs:
            p.stdin.close()
            p.wait()


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    elif len(sys.argv) == 3:
        main()
    else:
        raise SystemExit("Usage: python benchmark_rank4_interleaved.py BASELINE_PYTHON PATCHED_PYTHON")
