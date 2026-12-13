"""Check release-to-release changes without comparing separated timing runs."""
from pathlib import Path
import sys
import os
import json
import subprocess
import statistics
import tempfile
import time

def worker(rev):
    sys.path.insert(0,str(Path(rev).resolve()))
    sys.argv = ["evaluate.py","mps",rev,"tip-compare"]
    import evaluate as ev
    def measure(step, args, kernels, *_):
        print(json.dumps([label,kernels]),flush=True)
        for line in sys.stdin:
            if line.strip() == "next":
                return
            for _ in range(4):
                step(args)
            ev.sync()
            start=time.perf_counter()
            for _ in range(48):
                step(args)
            ev.sync()
            print((time.perf_counter()-start)*1e6/48,flush=True)
    for label,fn,shapes in ev.cases():
        if label in ("linear-opt-in","reshape","softmax_split-medium","control","products-0","groupnorm-silu"):
            ev.run(label,fn,shapes,True,measure)

if len(sys.argv)==2:
    worker(sys.argv[1])
else:
    workers=[]
    for rev in sys.argv[1:]:
        env=dict(os.environ, TORCHINDUCTOR_CACHE_DIR=tempfile.mkdtemp())
        workers.append(subprocess.Popen([sys.executable,__file__,rev],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env,text=True))
    try:
        for _ in range(6):
            desc=[json.loads(p.stdout.readline()) for p in workers]
            assert desc[0][0]==desc[1][0]
            samples=[]
            for r in range(20):
                pair=[0,0]
                for i in (r%2,1-r%2):
                    print("run",file=workers[i].stdin,flush=True)
                    pair[i]=float(workers[i].stdout.readline())
                samples.append(pair)
            for p in workers:
                print("next",file=p.stdin,flush=True)
            print(json.dumps(dict(revs=sys.argv[1:],case=desc[0][0],samples=samples,
                                 median_us=[statistics.median(x) for x in zip(*samples)],
                                 ratios=statistics.quantiles([a/b for a,b in samples]))),flush=True)
        for p in workers:
            assert p.wait()==0
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
