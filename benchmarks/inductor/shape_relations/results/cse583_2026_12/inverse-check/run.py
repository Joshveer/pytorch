from pathlib import Path
import importlib.abc
import importlib.util
import sys
import unittest
root = Path(__file__).resolve().parent
if sys.argv[1]=="fixed":
    class Override(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname=="torch._inductor.fx_passes.post_grad":
                return importlib.util.spec_from_file_location(fullname,root/'torch/_inductor/fx_passes/post_grad.py')
    sys.meta_path.insert(0,Override())
device = sys.argv[2]
sys.argv=sys.argv[:1]
sys.path.insert(0,str(root/'test/inductor'))
import test_pattern_matcher as suite
suite.GPU_TYPE=device
suite.TestPatternMatcher.device_type=device
tests = unittest.TestSuite(suite.TestPatternMatcher(name) for name in dir(suite.TestPatternMatcher) if name.startswith('test_splitwithsizes_cat'))
result=unittest.TextTestRunner(verbosity=2).run(tests)
sys.exit(not result.wasSuccessful())
