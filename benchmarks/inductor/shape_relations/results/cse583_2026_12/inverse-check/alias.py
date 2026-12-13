"""The output must be a new tensor even when values and strides match."""
import torch


def fn(x):
    return torch.cat(x.split([2, 2], dim=1), dim=1)


if __name__ == "__main__":
    x = torch.arange(16.0).view(4, 4)
    saved = x.clone()
    y = torch.compile(fn, fullgraph=True, dynamic=False)(x)
    torch.testing.assert_close(y, fn(x))
    y[0, 0] = -1
    print(torch.version.git_version, "input after mutating result:", x[0, 0].item())
    torch.testing.assert_close(x, saved)
