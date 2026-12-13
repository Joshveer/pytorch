"""Compare stock compound predicates with their parenthesized form, in-process only."""
import inspect
import sys
import textwrap
from torch.fx.experimental.symbolic_shapes import ShapeEnv

original = ShapeEnv.produce_guards_expression
source = textwrap.dedent(inspect.getsource(original))
needle = 'return " and ".join(produced_guards)'
assert source.count(needle)==1
replacement = '''parts = tuple(produced_guards)
        combined = " and ".join(parts)
        grouped = " and ".join("(" + part + ")" for part in parts)
        saved_conditions[combined] = parts
        saved_conditions[grouped] = parts
        return grouped if fix else combined'''
namespace = dict(original.__globals__)
namespace.update(fix=sys.argv.pop() == "fix",saved_conditions={})
exec("from __future__ import annotations\n"+source.replace(needle,replacement),namespace)
ShapeEnv.produce_guards_expression = namespace["produce_guards_expression"]
original_eval = ShapeEnv.evaluate_guards_expression
def observe(self, code, args):
    result = original_eval(self, code, args)
    parts = namespace["saved_conditions"].get(code)
    if parts and all(isinstance(a,int) for a in args):
        failed = [p for p in parts if not original_eval(self,p,args)]
        print("conditions",len(parts),"combined",result,"failed",failed,"disjunctions",[p for p in parts if " or " in p])
    return result
ShapeEnv.evaluate_guards_expression = observe
import minimize
