"""Load an isolated _refs candidate while retaining the job's native build."""
import importlib.abc
import importlib.util
import sys
from pathlib import Path

source = Path("../../pytorch/torch/_refs").resolve()
shapes = {
    "large": ((40, 84, 256), (5, 8, 12, 7)),
    "small": ((8, 15, 32), (2, 3, 4, 5)),
    "reverse": ((5, 8, 12, 7, 256), (40, 84)),
    "control": ((40, 84, 256), (5, 8, 84)),
    "rank5": ((40, 84, 256), (5, 8, 3, 4, 7)),
    "cross": ((42, 120, 128), (5, 7, 12, 12)),
}

class Candidate(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch._refs":
            return importlib.util.spec_from_file_location(fullname, Path("candidate_refs.py").resolve(),
                                                          submodule_search_locations=[str(source)])

if sys.argv[1] == "expand":
    sys.meta_path.insert(0, Candidate())
import torch
assert torch.version.git_version.startswith("b5a0aeeb")
assert Path(torch._refs.__file__).resolve() == (Path("candidate_refs.py").resolve() if sys.argv[1]=="expand" else source/"__init__.py")
