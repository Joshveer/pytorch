"""Evaluate a narrower proof in an isolated process, keeping the rank scope fixed."""
import difflib
import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys

out = Path(__file__).resolve().parent
work = Path(os.environ["RESHAPE_SCRATCH"])
src = Path(sys.prefix) / "lib/python3.13/site-packages/torch/_refs/__init__.py"

def install():
    original = src.read_text()
    marker = "    # Handles general case: a 1+D tensor reshaped into a distinct 1+D shape"
    assert original.count(marker)==1
    code = original.replace("    if is_contiguous_or_false(a):\n        # Special-cases for nd_to_1d", "    contiguous = is_contiguous_or_false(a)\n    if contiguous:\n        # Special-cases for nd_to_1d")
    code = code.replace(marker, """    # Splitting contiguous dimensions greedily can specialize on which
    # source dimension is divisible by a symbolic target dimension.
    if (
        contiguous
        and a.ndim == 2
        and len(shape) > a.ndim
        and builtins.any(isinstance(s, torch.SymInt) for s in shape)
    ):
        from torch.fx.experimental.symbolic_shapes import statically_known_true

        # A trailing singleton can carry a noncanonical stride through a view.
        if statically_known_true(a.stride(-1) == 1):
            return torch.as_strided(a, shape, utils.make_contiguous_strides_for(shape))

""" + marker)
    filename = "torch/_refs/__init__.py"
    (out/'candidate.patch').write_text("".join(difflib.unified_diff(
        original.splitlines(True),code.splitlines(True),"a/"+filename,"b/"+filename)))
    target = work/'narrow'/filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code)
    class Overlay(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target_path=None):
            if fullname=="torch._refs":
                return importlib.util.spec_from_file_location(fullname, target,
                    submodule_search_locations=[str(src.parent)])
    sys.meta_path.insert(0, Overlay())
