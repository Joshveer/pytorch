"""Standalone MPS correctness check. Use the pristine nightly interpreter."""
import torch

def fn(x, y):
    return x.amax(-1).reshape(y.shape) + y

def inputs(source, target):
    x = torch.randn(source, device="mps", requires_grad=True)
    y = torch.randn(target, device="mps", requires_grad=True)
    for t in (x, y):
        for d in range(t.ndim):
            torch._dynamo.mark_dynamic(t, d)
    return x, y

torch.manual_seed(583)
print(torch.__version__, torch.version.git_version)
compiled = torch.compile(fn, fullgraph=True)
for source, target in [
    ((40, 84, 256), (5, 8, 12, 7)),
    ((8, 15, 32), (2, 3, 4, 5)),
]:
    x, y = inputs(source, target)
    expected = fn(x,y)
    actual = compiled(x,y)
    print(target, "actual/eager strides", actual.stride(), expected.stride(),
          "wrong elements", (~torch.isclose(actual, expected)).sum().item())
    torch.testing.assert_close(actual, expected, check_stride=True)
