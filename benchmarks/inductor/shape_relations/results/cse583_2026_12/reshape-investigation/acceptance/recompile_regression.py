"""Hardware-independent Dynamo regression. The stock nightly fails the frame count."""
import sys
import unittest
from pathlib import Path

if sys.argv[1:] == ["candidate"]:
    import candidate
    candidate.install()
elif sys.argv[1:] == ["expand"]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream-dec10"))
    from compare import generate
    generate("expand")

import torch
import torch._dynamo.testing


class RecompileTests(unittest.TestCase):
    def test_dynamic_contiguous_view_reuses_graph(self):
        def fn(x, target):
            return x.view(target.shape)

        count = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, fullgraph=True, dynamic=True, backend=count)
        # Only the first view can split each source dimension independently.
        for rows, cols, shape in [(40, 84, (5, 8, 12, 7)), (8, 15, (2, 3, 4, 5))]:
            x = torch.arange(rows * cols + 9)[9:].view(rows, cols)
            target = torch.empty(shape)
            actual = compiled(x, target)
            torch.testing.assert_close(actual, fn(x, target), check_stride=True)
            self.assertEqual(actual.storage_offset(), 9)
            self.assertTrue(torch._C._is_alias_of(actual, x))
        self.assertEqual(count.frame_count, 1)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
