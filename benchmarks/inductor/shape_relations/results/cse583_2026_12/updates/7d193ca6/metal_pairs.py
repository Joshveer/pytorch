"""Alternate baseline and team GPU blocks for all correctness-passing M2 cases."""
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time

def worker(revision):
    sys.argv = ["evaluate.py", "mps", revision, "alternating"]
    import evaluate as ev
    def measure(step, args, kernels, launches):
        print(json.dumps(dict(name=label, dynamic=dynamic, kernels=kernels, launches=launches)), flush=True)
        for command in sys.stdin:
            if command.strip() == "next":
                return
            for _ in range(3):
                step(args)
            ev.sync()
            start = time.perf_counter()
            for _ in range(12):
                step(args)
            ev.sync()
            print((time.perf_counter()-start)*1e6/12, flush=True)
    for label, fn, shapes in ev.cases():
        if label.endswith("bf16"):
            continue
        for dynamic in (True,False):
            ev.run(label,fn,shapes,dynamic,measure)

def run():
    rng = random.Random(583)
    processes = []
    for rev in ("c7963399","7d193ca6"):
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=tempfile.mkdtemp())
        processes.append(subprocess.Popen([sys.executable,__file__,rev],stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE,env=env,text=True))
    try:
        for _ in range(42):
            a,b = [json.loads(p.stdout.readline()) for p in processes]
            assert a["name"] == b["name"] and a["dynamic"] == b["dynamic"]
            timings = []
            order = [0,1]*6
            rng.shuffle(order)
            for first in order:
                pair = [0,0]
                for idx in (first,1-first):
                    p = processes[idx]
                    print("run",file=p.stdin,flush=True)
                    pair[idx]=float(p.stdout.readline())
                timings.append(pair)
            for p in processes:
                print("next",file=p.stdin,flush=True)
            ratios = [x/y for x,y in timings]
            print(json.dumps(dict(name=a["name"],dynamic=a["dynamic"],
                         base_kernels=a["kernels"], team_kernels=b["kernels"],
                         base_launches=a["launches"], team_launches=b["launches"], base_us=statistics.median(x for x,y in timings),
                         team_us=statistics.median(y for x,y in timings),
                         quartiles=statistics.quantiles(ratios),order=order,
                         samples=timings)),flush=True)
        for p in processes:
            assert p.wait() == 0
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()

if __name__ == "__main__":
    if len(sys.argv)>1:
        worker(sys.argv[1])
    else:
        run()
