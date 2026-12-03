import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
import math
from collectives import *
from test_gemv import ktree2_twoway, ours
print("two-way (free-root) patterns vs the end-root ones, P <= 64")
print(f"   {'P':>3s} {'B':>5s} | {'ours(end-root)':>14s} {'MeshGEMV~':>10s} {'auto_free':>10s} | {'bound_end':>9s} {'bound_free':>10s} | auto_free/Mesh  auto_free/bound_free")
for P in (16, 32, 64):
    for B in (4, 16, 64, 256):
        o = ours(P, B); m_ = ktree2_twoway(P, B); af = auto_gen_free_root(P, B)
        lb = lower_bound(P, B); lbf = lower_bound_free_root(P, B)
        print(f"   {P:3d} {B:5d} | {o:14.0f} {m_:10.0f} {af:10.0f} | {lb:9.0f} {lbf:10.0f} | {af/m_:13.2f} {af/lbf:20.2f}")
