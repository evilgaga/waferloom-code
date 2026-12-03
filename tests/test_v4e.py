import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""All known schemes as parameter settings of the unified ring-circulation form.
Each is verified by the generic verifier and its cost compared with the earlier family/
lcm models (explicit evaluator, so sizes are small)."""
import math
from schedule_v4 import *
hw = HW()

def run(name, S, m, k, n, ref=None):
    ok, why = S.verify()
    c = S.cost(m, k, n, hw) if ok else {"cost": math.inf, "steps": S.steps, "maxhop": 0, "mem": 0}
    tag = "" if ref is None else ("  == earlier model" if abs(c["cost"] - ref) < 1e-6 * max(1, ref) else f"  (earlier model {ref:.0f})")
    print(f"   {name:34s} verified={str(ok):5s} steps={c['steps']:3d} maxhop={c['maxhop']:3d} mem={c['mem']:6.0f} cost={c['cost']:10.0f}{tag} {'' if ok else why}")

print("unified form: known schemes as parameter settings")
# Cannon / MeshGEMM on 8x8, 256^3
ref = analytic_family_cost(8, 8, 8, 1, "identity", "identity", 256, 256, 256, hw)["cost"]
run("Cannon   K=8 d=1 sig=1 identity", circulation(8, 8, 8, 1, 1, 1, 1, 1, 1, "identity", "identity"), 256, 256, 256, ref)
ref = analytic_family_cost(8, 8, 8, 1, "interleave", "interleave", 256, 256, 256, hw)["cost"]
run("MeshGEMM K=8 d=1 sig=1 interleave", circulation(8, 8, 8, 1, 1, 1, 1, 1, 1, "interleave", "interleave"), 256, 256, 256, ref)
# layered non-square 12x18, K=18: R_A=18 (w), R_B=12 (h) with K=18 blocks -> density 1.5 on B ring
ref = analytic_family_cost(12, 18, 18, 1, "identity", "identity", 512, 512, 512, hw)["cost"]
run("layered 12x18 K=18 d=1 (B folded)", circulation(12, 18, 18, 1, 1, 1, 1, 1, 1, "identity", "identity"), 512, 512, 512, ref)
# replicated c=2 on 32x32: ring 32 positions, K=16 blocks -> each block at 2 positions
ref = analytic_replicated_cost(32, 32, 32, 2, "interleave", 256, 256, 256, hw)["cost"]
run("replicated c=2: K=32 d=2 skew=sig=2", circulation(32, 32, 32, 2, 2, 2, 2, 2, 2, "interleave", "interleave"), 256, 256, 256, ref)
# lcm scheme on 4x6: R=K=12 folded onto 6 columns / 4 rows
ref = analytic_lcm_cost(4, 6, 48, 48, 48, hw, place="identity")["cost"]
run("lcm 4x6: K=12 d=1 folded both axes", circulation(4, 6, 12, 1, 1, 1, 1, 1, 1, "identity", "identity"), 48, 48, 48, ref)
# allgather limit on 4x4: sigma=0 and every block at every position: R=4, K=1?  -> use K=4 blocks,
# multiplicity via R_A = 4 positions each holding all 4 blocks is 'density 4 at every position':
# modeled as K=4, R=1 (one ring position hosted by every column) -> every PE holds all blocks, 1 step
run("allgather limit 4x4: K=4 d=4 sig=0", circulation(4, 4, 4, 4, 4, 0, 0, 0, 0, "identity", "identity", steps=1), 64, 64, 64)
ref = analytic_family_cost(8, 8, 16, 2, "interleave", "interleave", 256, 256, 256, hw)["cost"]
run("batch family: K=16 d=2 skew=sig=2", circulation(8, 8, 16, 2, 2, 2, 2, 2, 2, "interleave", "interleave"), 256, 256, 256, ref)
print()
print("new points in the same space (verified, previously not expressible in either family):")
run("4x6 K=6 d=1 (non-square, 6 steps)", circulation(4, 6, 6, 1, 1, 1, 1, 1, 1, "interleave", "interleave"), 48, 48, 48)
run("8x8 K=8 sigma=(1,-1) counter-rotating", circulation(8, 8, 8, 1, 1, 1, -1, 1, -1, "interleave", "interleave"), 256, 256, 256)
run("8x8 K=8 skew/stride 3 (gcd(3,8)=1)", circulation(8, 8, 8, 1, 1, 3, 3, 3, 3, "identity", "identity"), 256, 256, 256)
run("8x8 K=16 d=(2,1) asymmetric density", circulation(8, 8, 16, 2, 1, 2, 1, 2, 1, "interleave", "interleave"), 256, 256, 256)
run("8x8 K=8 A replicated x2, B not (d=(2,1))", circulation(8, 8, 8, 2, 1, 2, 1, 2, 1, "interleave", "interleave"), 256, 256, 256)
run("8x8 K=8 d=(2,2) both replicated x2", circulation(8, 8, 8, 2, 2, 2, 2, 2, 2, "interleave", "interleave"), 256, 256, 256)
run("8x8 K=8 A replicated x4, B x1", circulation(8, 8, 8, 4, 1, 4, 1, 4, 1, "interleave", "interleave"), 256, 256, 256)
