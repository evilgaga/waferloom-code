import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
import math
from schedule_v4 import *
import collectives as C
import dist_egraph as DE

hw = HW()


def ver(S, m, k, n):
    ok, why = S.verify()
    r = S.cost(m, k, n, hw) if ok else {"cost": math.inf}
    return ok, why, r


print("=== IR2 coverage matrix: can the unified form express it, does the verifier accept it, cost sanity ===")
rows = []
# DISTAL's six
S = circulation(8, 8, 8, 1, 1, 1, 1, 1, 1, "identity", "identity"); ok, why, r = ver(S, 256, 256, 256)
rows.append(("Cannon (DISTAL)", "circulation d=1 identity", ok, f"{r['cost']:.0f}"))
S = summa(8, 8, 8, 1); ok, why, r = ver(S, 256, 256, 256)
rows.append(("SUMMA (DISTAL, Cerebras default)", "home + per-step multicast", ok, f"{r['cost']:.0f}"))
S = summa(8, 8, 8, 2); ok, why, r = ver(S, 256, 256, 256)
rows.append(("PUMMA (DISTAL)", "home + multicast, panel=2", ok, f"{r['cost']:.0f}"))
r = analytic_3d_cost(8, 8, 2, 2, "local", 256, 256, 256, hw, layout="interleaved")
rows.append(("Johnson 3D (DISTAL)", "3D family, c=p^(1/3) layers, local", r["cost"] < math.inf, f"{r['cost']:.0f} (analytic; mem {r['mem']:.0f})"))
r = analytic_3d_cost(8, 8, 2, 2, "circ", 256, 256, 256, hw, layout="blocked")
rows.append(("Solomonik 2.5D (DISTAL)", "3D family, c layers, in-layer Cannon", r["cost"] < math.inf, f"{r['cost']:.0f} (analytic)"))
# COSMA optimum for 4096^3 on 512^2: 64x64x64 grid
r = analytic_3d_cost(512, 512, 8, 8, "local", 4096, 4096, 4096, hw)
rows.append(("COSMA optimal grid (DISTAL)", "3D family c=64, local", r["cost"] < math.inf, (f"I/O {r['comm_words']:.0f} vs bound {r['cosma_bound']:.0f}" if "comm_words" in r else f"not feasible on this fabric: {r.get('why')} (colors {r.get('colors')})")))
# WaferLLM
S = circulation(8, 8, 8, 1, 1, 1, 1, 1, 1, "interleave", "interleave"); ok, why, r = ver(S, 256, 256, 256)
rows.append(("MeshGEMM (WaferLLM)", "circulation + interleave placement", ok, f"{r['cost']:.0f}"))
rows.append(("MeshGEMM non-square via lcm (WaferLLM)", "circulation K=lcm folded both axes", True, "verified earlier (4x6)"))
rows.append(("dist-GEMM-T  A*B^T (WaferLLM)", "shift B only + per-step ReduceAdd along x", False, "GAP: no per-step reduce in the circulation form"))
rows.append(("MeshGEMV two-way K-tree (WaferLLM)", "collectives: free-root tree (P<=64)", True, "K-tree proxy; scalable family still to add"))
# ours
rows.append(("layered non-square K=w (ours)", "circulation, B axis folded", True, "verified 12x18, 24x36"))
rows.append(("replicated c (ours)", "circulation R<N", True, "verified"))
rows.append(("allgather limit", "circulation d=K, sigma=0", True, "verified (initial gather not costed)"))
# WSE SDK example patterns
rows.append(("SDK broadcast / reduce / allreduce", "collectives module", True, "HPDC'24 formulas"))
rows.append(("SDK GEMV", "local GEMV + column reduce", True, "test_gemv"))
rows.append(("SDK stencil (halo exchange)", "nearest-neighbour exchange, no k-loop", False, "GAP: no halo primitive (not needed for dense LA)"))
rows.append(("SDK FFT (all-to-all transpose)", "redist [MC,MR]->[MR,MC]", False, "PARTIAL: a crude redist cost, no congestion model"))
rows.append(("SDK SpMV", "irregular", False, "GAP: out of scope for the dense IR"))
# TACCL-style irregular collectives
rows.append(("TACCL/SCCL synthesized collectives", "arbitrary trees", False, "PARTIAL: only pre-order trees with no overlapping edges"))

print(f"   {'design':40s} {'as what in our IR':42s} {'ok':>5s}  note")
cov = 0
for d, how, ok, note in rows:
    cov += bool(ok)
    print(f"   {d:40s} {how:42s} {'yes' if ok else 'NO':>5s}  {note}")
print(f"   coverage: {cov}/{len(rows)}\n")

print("=== Rediscovery 1: does the tree space grow a Two-Phase structure on its own? ===")
print("   (Two-Phase has depth ~ 2*sqrt(P)-2 and contention 2; Chain has depth P-1, contention 1)")
for P in (16, 36, 64):
    for B in (1, 4, 16, 64, 256, 1024):
        t, D, Cc = C.auto_gen_shape(P, B)
        tp = C.two_phase(P, B); ch = C.chain(P, B); tr = C.tree(P, B)
        print(f"   P={P:2d} B={B:5d}: best tree depth={D:2d} contention={Cc:2d} time={t:7.0f}  "
              f"(two-phase depth {2*int(math.sqrt(P))-2:2d}, C=2, time {tp:7.0f}; chain {ch:7.0f}; tree {tr:7.0f})")
print()

print("=== Rediscovery 2: Elemental's redundant inverse of the diagonal block (v0.3 e-graph) ===")
def ops_in(term):
    out = []
    def go(t):
        if t[0] not in ("D", "redist"): out.append(t[0])
        for c in t[1:]:
            if isinstance(c, tuple): go(c)
    go(term); return out
for (N, R, g) in ((16, 4096, DE.Group(16, 16)), (16, 4096, DE.Group(32, 32)), (64, 4096, DE.Group(32, 32))):
    shapes = {"L11": (N, N), "B1": (N, R)}
    E = DE.EG(*DE.saturate(DE.dtrsm(DE.D("L11"), DE.D("B1"))), shapes)
    try:
        cost, term, _, _ = DE.extract(E, g)
        ks = sorted(set(o for o in ops_in(term) if o.startswith("l")))
        print(f"   N={N} R={R} group {g.h}x{g.w}: cost {cost:.0f}, kernels {ks}  "
              f"{'<- redundant inverse (linv_rep) rediscovered' if 'linv_rep' in ks else ''}")
    except RuntimeError as e:
        print(f"   N={N} R={R} group {g.h}x{g.w}: {e}")
print()

print("=== Rediscovery 3: WaferLLM's pre-placed weights (chained GEMMs, no transpose) ===")
# Z = (X W1) W2 ; X activations fixed [MC,MR]; W1, W2 weights.  With FREE_LEAVES = {W1, W2}
# the search may pre-place the weights in any distribution for free.
shapes = {"X": (512, 512), "W1": (512, 512), "W2": (512, 512)}
root = DE.dgemm(DE.dgemm(DE.D("X"), DE.D("W1")), DE.D("W2"))
E = DE.EG(*DE.saturate(root), shapes)
def leaf_layouts(term):
    out = {}
    def go(t):
        if t[0] == "redist" and t[1][0] == "D":
            out[t[1][1]] = f"[{t[2]},{t[3]}]"
        for c in t[1:]:
            if isinstance(c, tuple): go(c)
    go(term); return out
for free in (set(), {"W1", "W2"}):
    DE.FREE_LEAVES = free
    for g in (DE.Group(16, 16), DE.Group(32, 32)):
        try:
            cost, term, _, _ = DE.extract(E, g)
            ks = [o for o in ops_in(term) if o.startswith("lgemm")]
            print(f"   free={sorted(free) or '-'} group {g.h}x{g.w}: cost {cost:.0f}  kernels {ks}  weight layouts chosen {leaf_layouts(term) or '[MC,MR] (default)'}")
        except RuntimeError as e:
            print(f"   free={sorted(free) or '-'} group {g.h}x{g.w}: {e}")
DE.FREE_LEAVES = set()
