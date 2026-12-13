"""Alternate already-compiled variants, synchronizing each timed block."""
import json
import statistics
import subprocess
import sys

names = ["control", "softmax_split-large", "reshape", "xsa_unsqueeze-fp32", "xsa_expand-fp32"]
device = sys.argv[1]
if len(sys.argv) > 2:
    sys.argv = ["evaluate.py", device, sys.argv[2], "paired"]
    import evaluate as ev
    for label, fn, shapes in ev.cases():
        if label not in names:
            continue
        def measure(step, args, kernel_counts):
            print(json.dumps([label, kernel_counts]), flush=True)
            for line in sys.stdin:
                if line.strip() == "next":
                    break
                for _ in range(8):
                    step(args)
                ev.sync()
                start = ev.time.perf_counter()
                for _ in range(16):
                    step(args)
                ev.sync()
                print((ev.time.perf_counter()-start)*1e6/16, flush=True)
        ev.run(label, fn, shapes, True, measure)
else:
    procs = [subprocess.Popen([sys.executable, __file__, device, rev], stdin=subprocess.PIPE,
             stdout=subprocess.PIPE, text=True) for rev in ["c7963399", "b5a0aeeb"]]
    for _ in names:
        desc = [json.loads(p.stdout.readline()) for p in procs]
        assert desc[0][0] == desc[1][0]
        samples = []
        for j in range(16):
            pair = [0, 0]
            for k in (j%2, 1-j%2):
                print("run", file=procs[k].stdin, flush=True)
                pair[k] = float(procs[k].stdout.readline())
            samples.append(pair)
        for p in procs:
            print("next", file=p.stdin, flush=True)
        ratios = [a/b for a,b in samples]
        print(json.dumps(dict(case=desc, speedup=statistics.median(ratios),
                              quartiles=statistics.quantiles(ratios), samples=samples)), flush=True)
    for p in procs:
        assert p.wait() == 0
