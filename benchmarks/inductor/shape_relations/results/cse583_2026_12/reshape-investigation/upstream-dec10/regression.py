"""Run with a fresh Inductor cache. The second call should preserve every value."""
import sys
import torch


def reshape_add(x, y):
    return x.reshape(y.shape) + y


def test_shape_change(device):
    compiled = torch.compile(reshape_add, fullgraph=True)
    for source, target in [((40, 84), (5, 8, 12, 7)), ((8, 15), (2, 3, 4, 5))]:
        x = torch.arange(source[0] * source[1], dtype=torch.float32, device=device)
        x = x.reshape(source).requires_grad_()
        y = torch.ones(target, device=device, requires_grad=True)
        for t in (x, y):
            for dim in range(t.ndim):
                torch._dynamo.mark_dynamic(t, dim)
        expected = reshape_add(x, y)
        actual = compiled(x, y)
        print(target, actual.stride(), expected.stride(), int((actual != expected).sum()))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert actual.stride() == expected.stride()


if __name__ == "__main__":
    print(torch.__version__, torch.version.git_version)
    test_shape_change(sys.argv[1] if len(sys.argv) > 1 else "cpu")
