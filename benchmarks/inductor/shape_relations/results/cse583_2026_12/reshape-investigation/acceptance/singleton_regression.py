"""Compare exact traced strides for a contiguous but noncanonical singleton."""
from pathlib import Path
import sys
import unittest

if sys.argv[1:] == ["candidate"]:
    import candidate
    candidate.install()
elif sys.argv[1:] == ["expand"]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream-dec10"))
    from compare import generate
    generate("expand")

import torch
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv


class TestTrailingSingleton(unittest.TestCase):
    def test_symbolic_view_keeps_trailing_stride(self):
        x = torch.empty_strided((120, 1), (1, 9))
        target = torch.empty(2, 3, 4, 5, 1)
        expected = x.view(target.shape)
        self.assertTrue(x.is_contiguous())
        self.assertEqual(expected.stride(-1), 9)

        mode = FakeTensorMode(shape_env=ShapeEnv())
        a = mode.from_tensor(x, static_shapes=False, source=LocalSource("a"))
        b = mode.from_tensor(target, static_shapes=False, source=LocalSource("b"))
        with mode:
            actual = a.view(b.shape)
        self.assertEqual(actual.stride(), expected.stride())
        self.assertTrue(torch._C._is_alias_of(actual, a))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
