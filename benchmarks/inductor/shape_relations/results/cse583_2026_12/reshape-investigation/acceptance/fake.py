"""CPU-only check of symbolic layout expressions with no generated GPU kernels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"upstream-dec10"))
from compare import generate
if sys.argv[1] == "candidate":
    import candidate
    candidate.install()
else:
    generate(sys.argv[1])
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch._dynamo.source import LocalSource
from torch.utils._sympy.functions import FloorDiv

def probe(source, target, stride=None):
    x = torch.empty_strided(source,stride) if stride else torch.empty(source)
    y = torch.empty(target)
    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    a = mode.from_tensor(x, static_shapes=False, source=LocalSource("x"))
    b = mode.from_tensor(y, static_shapes=False, source=LocalSource("y"))
    with mode:
        z = a.view(b.shape)
    print('Shapes', source,target, 'strides', x.stride(), a.stride(), z.stride())
    print('Guards', [str(g.expr) for g in env.guards])
    print('Symbolic', [str(v.node.expr) if isinstance(v,torch.SymInt) else str(v) for v in z.stride()])

for shapes in [((40,84),(5,8,12,7)),((40,84),(5,8,12,7,1)), ((40,84),(5,8,84)), ((40,84),(4,840)), ((40,84),(80,42)), ((120,1),(2,3,4,5,1),(1,9)), ((40,1),(8,5,1),(1,7)), ((4,8,28),(2,16,4,7))]:
    probe(*shapes)
