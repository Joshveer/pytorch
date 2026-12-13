"""Test one candidate change to the inverse split-cat predicate in this process."""
import json
import sys

import torch
from torch._inductor.fx_passes import post_grad
from torch._inductor.utils import run_and_get_code

from repro import fn


def folded_view(x):
    left, right = x.split([2, 2], dim=1)
    joined = torch.cat((left, right), dim=1)
    return joined.t().as_strided((4,), (1,), 0) + 1


def simple(x):
    left, right = x.split([2, 2], dim=1)
    return torch.cat((left, right), dim=1).sin()


def returned(x):
    left, right = x.split([2, 2], dim=1)
    return torch.cat((left, right), dim=1)


def returned_view(x):
    return returned(x).t()


def sin_then_stride(x):
    return returned(x).sin().as_strided((4,), (1,), 0) + 1


def check(match):
    valid = original(match)
    if valid:
        cat = match.output_node()
        sensitive = post_grad._depends_on_storage_offset(cat)
        exposed = any(node.op == "output" for node in post_grad._storage_users(cat))
        decisions.append(dict(raw=sensitive, output=exposed))
        if mode == "metadata":
            return not exposed and post_grad.same_tensor_meta(
                cat, match.kwargs["input_"], skip_storage_offset=not sensitive
            )
        if mode == "users":
            return post_grad._has_only_layout_insensitive_users([cat])
        if mode == "guard" and (sensitive or exposed):
            return False
    return valid


mode = sys.argv[1]
assert mode in ("stock", "guard", "metadata", "users")
torch._inductor.config.force_disable_caches = True
original = post_grad.is_valid_splitwithsizes_cat
entries = [e for group in post_grad.pass_patterns[2].patterns.values()
           for e in group if e.extra_check is original]
assert entries
for entry in entries:
    entry.extra_check = check

inputs = {
    "offset": torch.arange(20.0).view(5, 4)[1:],
    "transpose": torch.arange(16.0).view(4, 4).t(),
    "plain": torch.arange(16.0).view(4, 4),
}
for case in (fn, folded_view, simple, returned, returned_view, sin_then_stride):
    for label, x in inputs.items():
        torch._dynamo.reset()
        decisions = []
        expected = case(x)
        actual, code = run_and_get_code(torch.compile(case, fullgraph=True, dynamic=False), x)
        print(json.dumps(dict(version=torch.version.git_version, mode=mode, case=case.__name__,
                              layout=label, decisions=decisions,
                              wrong=int((expected != actual).sum()),
                              actual_stride=actual.stride(), expected_stride=expected.stride(),
                              actual_offset=actual.storage_offset(), expected_offset=expected.storage_offset(),
                              aliases_input=torch._C._is_alias_of(actual, x),
                              eager_aliases_input=torch._C._is_alias_of(expected, x))))
