import json
import sys
import importlib.abc
import importlib.util
from pathlib import Path
class Overlay(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch._inductor.fx_passes.post_grad":
            return importlib.util.spec_from_file_location(fullname, Path(sys.argv[2]).resolve())
sys.meta_path.insert(0, Overlay())
import torch
from torch._inductor.fx_passes import post_grad as p
from torch._inductor.utils import run_and_get_code
from torch._dynamo.utils import counters

def joined(x):
    return torch.cat(x.split([32,32],dim=1),dim=1)
def sum_rows(x):
    return joined(x).sum(-1)
def reduce_max(x):
    return joined(x).amax(-1)
def sin_sum(x):
    return joined(x).sin().sum(-1)
def visible_sin(x):
    return joined(x).sin()
def internal(x):
    return joined(x.sin())
def output(x):
    return joined(x)
def no_read(x):
    return joined(x).t().sum(0)
def observed(x):
    return joined(x).sin().as_strided((8,),(1,),0)
def observed_offset(x):
    return joined(x).as_strided((8,),(1,),0)

def mixed(x):
    y=joined(x)
    return y.amax(-1),y.sin().as_strided((8,),(1,),0)
def sum_after(x):
    return joined(x).sum(0).as_strided((8,),(1,),0)
def max_after(x):
    return joined(x).amax(-1).as_strided((8,),(1,),0)


device=sys.argv[1]

torch._inductor.config.force_disable_caches = True
def reduce_min(x):
    return joined(x).amin(-1)

def reduce_all(x):
    return joined(x).sum()

def both_reductions(x):
    cat = joined(x)
    return cat.amax(-1), cat.amin(-1)

def mean_rows(x):
    return joined(x).mean(-1)

def std_rows(x):
    return joined(x).std(-1)

def maximum_and_index(x):
    return joined(x).max(-1)

def nonlinear(x):
    return joined(x).logsumexp(-1)

def count_above_zero(x):
    return joined(x).count_nonzero(-1)

def extremum(x):
    return joined(x).argmax(-1)

def two_outputs(x):
    return torch.var_mean(joined(x), dim=-1)

def lengths(x):
    return torch.linalg.vector_norm(joined(x), dim=-1)

for fn in [mean_rows, std_rows, maximum_and_index, nonlinear, count_above_zero,
           extremum, two_outputs, lengths, sum_rows, reduce_max, reduce_min, reduce_all, both_reductions, sin_sum, visible_sin, internal, output, no_read,
           observed, observed_offset, sum_after, max_after, mixed]:
    for name, x in [("plain", torch.arange(4096.,device=device).view(64,64)),
                    ("offset", torch.arange(4160.,device=device).view(65,64)[1:]),
                    ("transposed",torch.arange(4096.,device=device).view(64,64).t())]:
        assert (x.storage_offset() == 64) == (name == "offset")
        torch._dynamo.reset()
        counters.clear()
        actual, code = run_and_get_code(torch.compile(fn,fullgraph=True,dynamic=False),x)
        expected = fn(x)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4, check_stride=True)
        for out in actual if isinstance(actual,tuple) else (actual,):
            assert not torch._C._is_alias_of(out, x)
        print(json.dumps(dict(op=fn.__name__, layout=name, correct=True,
                              matches=counters["inductor"]["pattern_matcher_count"])),flush=True)
