"""Replay generated Metal dispatches with fixed buffers and MPS event timing."""
import json
import random
import runpy
import statistics
from pathlib import Path
import torch

root = Path(__file__).resolve().parent
torch.manual_seed(583)
x = torch.randn(40,84,256,device='mps')
y = torch.randn(5,8,12,7,device='mps')
ref = x.amax(-1).reshape(y.shape)+y

def capture(variant):
    source = 'team' if variant in ('single_lane','flat_store') else variant
    code = (root/f'{source}-large.txt').read_text()
    if variant == 'single_lane':
        code = code.replace('        out_ptr1[','        if (r0_index == 0) out_ptr1[')
    if variant == 'flat_store':
        # The output is contiguous for this fixed shape. Keep the same launch signature.
        assert ref.is_contiguous()
        start = code.index('out_ptr1[')
        end = code.index('] = static_cast<float>(tmp3)',start)
        code = code[:start] + 'out_ptr1[x0' + code[end:]
    env = {'__name__':'replay'}
    exec(compile(code,variant,'exec'),env)
    launches=[]
    def wrap(kernel):
        def record(*args,**kwargs):
            def run():
                kernel(*args,**kwargs)
            launches.append(run)
            run()
        return record
    for key in list(env):
        if key.startswith('generated_kernel_'):
            env[key]=wrap(env[key])
    out,=env['call']([40,84,256,x,5,8,12,7,y])
    torch.testing.assert_close(out,ref,check_stride=True)
    return launches,out

def measure(launches):
    for _ in range(5):
        for fn in launches:
            fn()
    torch.mps.synchronize()
    start,end=torch.mps.Event(enable_timing=True),torch.mps.Event(enable_timing=True)
    start.record()
    for _ in range(48):
        for fn in launches:
            fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/48

runs={k:capture(k) for k in ('base','team','expand','single_lane','flat_store')}
ops={k:v[0] for k,v in runs.items()}
assert len(ops['base'])==2
ops['max_only']=ops['base'][:1]
ops['add_only']=ops['base'][1:]
rng=random.Random(583)
samples=[]
keys=list(ops)
for _ in range(3):
    rng.shuffle(keys)
    for i in range(len(keys)):
        samples.append({k:measure(ops[k]) for k in keys[i:]+keys[:i]})
for _,out in runs.values():
    torch.testing.assert_close(out,ref,check_stride=True)
report=dict(median_us={k:statistics.median(r[k] for r in samples) for k in keys},
            paired_slowdown=statistics.quantiles([r['team']/r['base'] for r in samples]),
            samples=samples)
print(report['median_us'],report['paired_slowdown'])
(root/'replay-flat.json').write_text(json.dumps(report,indent=2))
