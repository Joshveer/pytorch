import torch

graphs = []

def backend(gm, inputs):
    graphs.append(gm)
    return gm.forward

def f(x, y):
    return x.view(y.shape)

compiled = torch.compile(f, backend=backend, dynamic=True, fullgraph=True)
for src, dst in [((40, 84), (5, 8, 12, 7)), ((8, 15), (2, 3, 4, 5))]:
    x, y = torch.randn(src), torch.empty(dst)
    torch.testing.assert_close(compiled(x, y), f(x, y), check_stride=True)
    print(len(graphs))
