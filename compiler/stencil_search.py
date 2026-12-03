import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Mapping-layer search for the iterated stencil (class B): the search variable is the PE-grid shape
(h x w with h*w = P), i.e. the tile shape bx x by, which sets the halo words per iteration (2(bx+by)) against
the compute (5 bx by) and the number of neighbours.  Cost = steady-state per-iteration cycles of the DAG model
with the lean-carrier constants (HOP=10, LINK_W=1, TASK=30, fitted on the CS-3 GEMV chain points; HOP_PT=5
uncalibrated) and the UNCALIBRATED kernel costs localgen.cost_stencil / cost_halo."""
import sys, math; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import dataflow as DF, cost_dag as CD, localgen

def steady(h, w, Ny, Nx):
    S = DF.stencil_2d(h, w, Ny, Nx, 4); bx, by = S.stencil
    CD.RATES["stencil"] = localgen.cost_stencil(bx, by) / (5 * bx * by)
    CD.RATES["halo"] = localgen.cost_halo(bx, by) / (2 * (bx + by))
    return DF.steady_cost(S, lambda X: CD.simulate(X, HOP=10, LINK_W=1, TASK=30, relay=False, HOP_PT=5, contention=True)), (bx, by)

if __name__ == "__main__":
    for P, Ny, Nx in ((64, 64, 64), (64, 256, 256), (64, 1024, 64), (256, 512, 512)):
        print(f"\nfield {Ny}x{Nx} on {P} PEs: per-iteration steady-state cycles by grid shape")
        rows = []
        for h in (d for d in range(1, P + 1) if P % d == 0):
            w = P // h
            if Ny % h or Nx % w or Ny // h < 2 or Nx // w < 2: continue
            c, (bx, by) = steady(h, w, Ny, Nx)
            halo = 2 * (bx + by); rows.append((c, h, w, bx, by, halo, 5 * bx * by))
        for c, h, w, bx, by, halo, fl in sorted(rows):
            print(f"  grid {h:3d}x{w:<3d} tile {bx:3d}x{by:<3d}  halo words {halo:4d}  flops {fl:6d}  cycles/iter {c:8.0f}")
