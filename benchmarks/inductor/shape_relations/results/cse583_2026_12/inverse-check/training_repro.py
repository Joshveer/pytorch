"""Minimal test of forward loss and gradients. Default compiler and cache settings."""
import sys
import torch


def loss(x):
    joined = torch.cat(x.split([2, 2], dim=1), dim=1)
    return joined.as_strided((4,), (1,), 0).square().sum()


device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
x = torch.arange(20., device=device).view(5, 4)[1:].requires_grad_()
expected = loss(x)
actual = torch.compile(loss, fullgraph=True)(x)
ref_grad, = torch.autograd.grad(expected, x)
grad, = torch.autograd.grad(actual, x)
print(torch.__version__, device)
print("eager", expected.item(), ref_grad[0].tolist())
print("compiled", actual.item(), grad[0].tolist())
torch.testing.assert_close((actual, grad), (expected, ref_grad))
