"""Run the shape-relation tests against the editable compiler checkout.

The historical overlay copied one simplifier and a post-grad hook. The current
pass also depends on scheduler and code generation changes, so a partial
overlay on an unrelated installation cannot validate this checkout.
"""

import runpy
from pathlib import Path

import torch


def main():
    root = Path(__file__).resolve().parents[2]
    if Path(torch.__file__).resolve() != (root / "torch/__init__.py").resolve():
        raise RuntimeError(
            "Use an editable PyTorch build from this checkout. "
            f"Imported torch from {torch.__file__}"
        )
    runpy.run_path(
        str(root / "test/inductor/test_shape_relation_fusion.py"),
        run_name="__main__",
    )


if __name__ == "__main__":
    main()
