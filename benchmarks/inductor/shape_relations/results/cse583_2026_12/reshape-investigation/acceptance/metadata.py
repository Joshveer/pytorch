"""Compare generated FakeTensor metadata to concrete views and rejected shapes."""
from pathlib import Path
import sys
if sys.argv[1] == "candidate":
    import candidate
    candidate.install()
elif sys.argv[1] == "expand":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"upstream-dec10"))
    from compare import generate
    generate("expand")
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._dynamo.source import LocalSource
from torch.fx.experimental.symbolic_shapes import ShapeEnv


def as_concrete(value):
    return int(value.node.hint) if isinstance(value,torch.SymInt) else value


def probe(name,x,shape):
    y=torch.empty(shape)
    env=ShapeEnv()
    mode=FakeTensorMode(shape_env=env)
    a=mode.from_tensor(x,source=LocalSource('x'),static_shapes=False)
    b=mode.from_tensor(y,source=LocalSource('y'),static_shapes=False)
    actual=None
    expected=None
    try:
        expected=x.view(shape)
    except (RuntimeError,ValueError):
        pass
    try:
        with mode:
            actual=a.view(b.shape)
    except (RuntimeError,ValueError):
        if expected is not None:
            raise
    assert (actual is None) == (expected is None)
    if expected is None:
        print(name,'both rejected')
        return
    assert tuple(map(as_concrete,actual.shape)) == tuple(expected.shape)
    assert tuple(map(as_concrete,actual.stride())) == tuple(expected.stride())
    assert as_concrete(actual.storage_offset()) == expected.storage_offset()
    assert torch._C._is_alias_of(a,actual) == torch._C._is_alias_of(x,expected)
    assert actual.is_conj() == expected.is_conj()
    assert actual.is_neg() == expected.is_neg()
    print(name, 'stride',expected.stride(), 'offset', expected.storage_offset(), 'guards',len(env.guards))

base=torch.arange(129,dtype=torch.float32)[9:].reshape(8,15)
shape=(2,3,4,5)
for label,x,target in [
    ('offset',base,shape),
    ('offset_target_singleton',base,(*shape,1)),
    ('offset_interior_singleton',base,(2,1,3,4,5)),
    ('noncanonical',torch.empty_strided((120,1),(1,9)),(*shape,1)),
    ('noncanonical_no_tail',torch.empty_strided((120,1),(1,9)),shape),
    ('first_singleton',torch.empty_strided((1,120),(99,1)),(*shape,1)),
    ('step_two',torch.arange(240)[::2].view(8,15),shape),
    ('empty',base[:0],(2,0,3,5)),
    ('copy_disallowed',base.T,shape),
    ('expand',base[0:1].expand(8,15),shape),
    ('wrong_numel',base,(2,3,4,6)),
    ('negative',base._neg_view(),shape),
    ('conjugate',base.to(torch.complex64).conj(),shape),
    ('repeated',base,(2,2,5,6)),
]:
    try:
        probe(label,x,target)
    except Exception as err:
        print(label, 'FAILED',type(err).__name__,str(err)[:180])
