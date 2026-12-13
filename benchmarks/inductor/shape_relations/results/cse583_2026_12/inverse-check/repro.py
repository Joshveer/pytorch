"""CPU-only torch.compile check for the fresh storage of a split then cat."""
import torch


def fn(x):
    left, right = x.split([2, 2], dim=1)
    joined = torch.cat((left, right), dim=1)
    return joined.as_strided((4,), (1,), 0) + 1


if __name__ == "__main__":
    print(torch.__version__, torch.version.git_version)
    compiled = torch.compile(fn, fullgraph=True, dynamic=False)
    cases = [torch.arange(20.0).view(5, 4)[1:], torch.arange(16.0).view(4, 4).t()]
    results = []
    for x in cases:
        expected = fn(x)
        actual = compiled(x)
        print(x.stride(), x.storage_offset(), expected.tolist(), actual.tolist())
        results.append((expected, actual))
    for expected, actual in results:
        torch.testing.assert_close(actual, expected)
