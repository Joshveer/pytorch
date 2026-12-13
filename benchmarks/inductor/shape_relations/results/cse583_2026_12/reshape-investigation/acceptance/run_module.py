"""Run test_recompiles.py with regression.patch applied in an external scratch checkout."""
from pathlib import Path
import sys
import unittest

variant, checkout = sys.argv[1:]
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(checkout).resolve()/"test/dynamo"))
if variant == "candidate":
    import candidate
    candidate.install()
elif variant == "expand":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"upstream-dec10"))
    from compare import generate
    generate("expand")
elif variant != "nightly":
    raise ValueError(variant)

import test_recompiles

suite = unittest.defaultTestLoader.loadTestsFromModule(test_recompiles)
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
