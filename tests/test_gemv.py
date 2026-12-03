import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""
y = x B on an h x w group.  B (K x N weights) is resident [MC,MR]: PE(i,j) holds a
(K/h x N/w) tile.  x is split into h segments along K and replicated along each row
(WaferLLM's decode layout).  Each PE computes a partial y_j (N/w words); the partials of
column j are reduced over the h PEs of the column.  The whole design question is the
reduce pattern, parameterised by (P = h, B = N/w words):

   Cerebras default   : chain (pipeline allreduce)                         [HPDC'24 Lemma 5.2]
   MeshGEMV (proxy)   : two-way 2-tree = two phases of grouped reductions,
                        each from both ends towards a middle root             (WaferLLM Sec 6)
   ours               : best of star/chain/tree/two-phase/auto-gen           [collectives.py]
   lower bound        : HPDC'24 Sec 5.6 DP (P <= 256)

Tables: ratio to the MeshGEMV proxy (<1 = better) and ratio to the lower bound.
"""
import math
from collectives import *

def ktree2_twoway(P: int, B: float) -> float:
    """proxy for MeshGEMV's two-way K-tree with K=2: groups of g = ceil(sqrt(P)) PEs
    chain-reduce from both ends to a middle root (depth g/2, root contention 2B), then
    the sqrt(P) roots chain-reduce from both ends to the global root (depth sqrt(P)/2,
    links of length g)."""
    if P == 1:
        return 0.0
    g = math.ceil(math.sqrt(P))
    phase1 = max(2 * B, B + g / 2) + (g / 2) * STAGE
    phase2 = max(2 * B, B + P / 2) + (math.ceil(P / g) / 2) * STAGE
    return phase1 + phase2


def ours(P: int, B: float) -> float:
    cands = [star(P, B), chain(P, B), tree(P, B), two_phase(P, B)]
    if P <= 64:
        cands.append(auto_gen(P, B))
    return min(cands)


def main():
    Ps = (16, 64, 256, 512, 720)
    Bs = (4, 8, 16, 64, 256, 1024)
    print("reduce time (cycles) of the per-column partial y_j: columns = B = N/w words")
    print("e.g. N=4096 on w=720 -> B=6; N=16384 on w=512 -> B=32; N=65536 on w=256 -> B=256\n")
    for P in Ps:
        print(f"P = h = {P}")
        print(f"   {'B':>5s} | {'chain(Cerebras)':>15s} {'MeshGEMV~':>10s} {'ours':>8s} {'bound':>8s} | "
              f"{'ours/Mesh':>9s} {'chain/Mesh':>10s} {'Mesh/bound':>10s} {'ours/bound':>10s} | ours picks")
        for B in Bs:
            c, m_, o = chain(P, B), ktree2_twoway(P, B), ours(P, B)
            lb = lower_bound(P, B) if P <= 256 else float("nan")
            cands = {"star": star(P, B), "chain": c, "tree": tree(P, B), "two_phase": two_phase(P, B)}
            if P <= 64:
                cands["auto_gen"] = auto_gen(P, B)
            pick = min(cands, key=cands.get)
            print(f"   {B:5d} | {c:15.0f} {m_:10.0f} {o:8.0f} {lb:8.0f} | {o/m_:9.2f} {c/m_:10.2f} "
                  f"{(m_/lb if lb == lb else float('nan')):10.2f} {(o/lb if lb == lb else float('nan')):10.2f} | {pick}")
        print()
    print("note: MeshGEMV~ is a model proxy of the two-way 2-tree, not WaferLLM's measured numbers;")
    print("WaferLLM reports 4-8x over the Cerebras pipeline allreduce; our model gives chain/Mesh above.")


if __name__ == "__main__":
    main()
