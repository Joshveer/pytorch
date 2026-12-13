"""Exhaustive small eager-layout check. Pure CPU and no compiler under test."""
from collections import defaultdict
from itertools import product
from math import prod
import torch

targets = defaultdict(list)
for n in range(3,6):
    for s in product(range(1,7), repeat=n):
        if prod(s) <= 36:
            targets[prod(s)].append(s)

checks = defaultdict(int)
first = {}
for sizes in product(range(1,7), repeat=2):
    m,n = sizes
    for strides in product(sorted(set([n,0,7])),[1,0,9]):
        x = torch.empty_strided(sizes, strides)
        if not x.is_contiguous():
            continue
        for target in targets[x.numel()]:
            ref = x.view(target)
            cand = x.as_strided(target, torch.empty(target).stride())
            markers = {'contiguous':True, 'input_gt1': min(sizes)>1, 'target_gt1':min(target)>1,
                       'last_stride_one':x.stride(-1)==1, 'last_input_gt1':n>1,
                       'last_target_gt1':target[-1]>1}
            for label, enabled in markers.items():
                if enabled:
                    checks[label] += 1
                    if ref.stride()!=cand.stride():
                        checks[label+' failures'] +=1
                        first.setdefault(label, (sizes,strides,target,ref.stride(),cand.stride()))
print(dict(checks))
print('First mismatches', first)
