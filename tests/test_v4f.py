import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
from schedule_v4 import *
hw = HW()
print("analytic circulation cost vs explicit evaluator")
cases = [("Cannon", (8,8,8,1,1,1,1,1,1,"identity","identity"), 256),
         ("MeshGEMM", (8,8,8,1,1,1,1,1,1,"interleave","interleave"), 256),
         ("layered 12x18", (12,18,18,1,1,1,1,1,1,"identity","identity"), 512),
         ("replicated c=2 32x32", (32,32,32,2,2,2,2,2,2,"interleave","interleave"), 256),
         ("lcm 4x6", (4,6,12,1,1,1,1,1,1,"identity","identity"), 48),
         ("batch K=16 d=2 8x8", (8,8,16,2,2,2,2,2,2,"interleave","interleave"), 256),
         ("4x6 K=6", (4,6,6,1,1,1,1,1,1,"interleave","interleave"), 48),
         ("both replicated x2 8x8", (8,8,8,2,2,2,2,2,2,"interleave","interleave"), 256)]
for name, p, mkn in cases:
    h,w,K,dA,dB,a,b,sA,sB,pa,pb = p
    S = circulation(*p); ok,_ = S.verify(); ex = S.cost(mkn,mkn,mkn,hw)
    an = analytic_circulation_cost(h,w,K,dA,dB,sA,sB,pa,pb,mkn,mkn,mkn,hw)
    print(f"   {name:24s} verified={ok} explicit={ex['cost']:10.1f} analytic={an['cost']:10.1f} "
          f"{'MATCH' if abs(ex['cost']-an['cost'])<1e-6*max(1,ex['cost']) else 'DIFF'} mem {ex['mem']:.0f}/{an['mem']:.0f}")
