"""Isolate which symbolic dimension accounts for split-head performance changes."""
from pathlib import Path
import json
import os
import sys
import subprocess
import statistics
import tempfile
import time
import random

def worker(revision):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    sys.argv = ["evaluate.py","mps",revision,"dimensions"]
    import evaluate as ev
    import torch
    from torch._inductor.graph import GraphLowering
    from unittest.mock import patch

    torch.manual_seed(583)
    for func in (ev.w.softmax_split,ev.w.layernorm_split,ev.w.rmsnorm_split):
        for mode, dims in (("fixed",()),("length",(1,)),("width",(2,)),("both",(1,2))):
            torch._dynamo.reset()
            def make(t,c):
                x=torch.randn(2,t,c,device="mps")
                for d in dims:
                    torch._dynamo.mark_dynamic(x,d)
                if func is not ev.w.rmsnorm_split:
                    return (x,)
                scale=torch.randn(c//8,device="mps")
                if 2 in dims:
                    torch._dynamo.mark_dynamic(scale,0)
                return (x,scale)
            inputs=make(512,512)
            alternate=make(384 if 1 in dims else 512,384 if 2 in dims else 512)
            codes=[]
            graphs=[]
            def backend(gm,args):
                graphs.append(1)
                return torch._inductor.compile(gm,args)
            with patch.object(GraphLowering,"save_output_code",codes.append):
                model=torch.compile(func,backend=backend,dynamic=False if not dims else None,fullgraph=True)
                for args in (inputs,alternate,inputs):
                    torch.testing.assert_close(model(*args),func(*args),atol=.0002,rtol=.0002)
            print(json.dumps(dict(fn=func.__name__,mode=mode,graphs=len(graphs),
                                  kernels=[c.count("= async_compile.metal(") for c in codes])),flush=True)
            for line in sys.stdin:
                if line.strip()=="next":
                    break
                for _ in range(5):
                    model(*inputs)
                ev.sync()
                start=time.perf_counter()
                for _ in range(48):
                    model(*inputs)
                ev.sync()
                print((time.perf_counter()-start)*1e6/48,flush=True)

def run():
    rng=random.Random(583)
    workers=[]
    for rev in ("c7963399","b5a0aeeb"):
        env=dict(os.environ,TORCHINDUCTOR_CACHE_DIR=tempfile.mkdtemp())
        workers.append(subprocess.Popen([sys.executable,__file__,rev],text=True,env=env,
                                        stdin=subprocess.PIPE,stdout=subprocess.PIPE))
    try:
        for _ in range(12):
            info=[json.loads(w.stdout.readline()) for w in workers]
            assert info[0]["fn"]==info[1]["fn"] and info[0]["mode"]==info[1]["mode"]
            order=[0,1]*8
            rng.shuffle(order)
            blocks=[]
            for first in order:
                pair=[0,0]
                for i in (first,1-first):
                    print("measure",file=workers[i].stdin,flush=True)
                    pair[i]=float(workers[i].stdout.readline())
                blocks.append(pair)
            for w in workers:
                print("next",file=w.stdin,flush=True)
            print(json.dumps(dict(base=info[0],team=info[1],samples=blocks,
                    quartiles=statistics.quantiles([x/y for x,y in blocks]),
                    median_us=[statistics.median(z) for z in zip(*blocks)])),flush=True)
        assert all(p.wait()==0 for p in workers)
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
if __name__=="__main__":
    if len(sys.argv)>1:
        worker(sys.argv[1])
    else:
        run()
