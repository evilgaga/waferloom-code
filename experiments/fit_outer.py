"""Outer-tile cost refit (2026-12-03) on the batch8 / batch9 CS-3 pairs (REPORT batch8+batch9, 2026-12-03).

The model priced every 2-D (mem4d) statement with the v2_outer bench fit (O_DSD 13.6 + len*len2/RATE 1.141), and the
outer-product tiles are built from such statements: the model then under-priced every outer package by 21-39% and over-
predicted the outer/row speedup on all eight pairs (GEMM 2.97x predicted, 1.59x measured).  This fit keeps the 1-D
(row) prices and the carrier constants (cost_dag.SILICON) and refits the two 2-D constants on the unrolled and role
8x8 points of both forms; the role Cholesky b=4/b=8 pair is reported, not fitted (its gap is carrier, not tile).

Usage: python experiments/fit_outer.py        writes experiments/fit_outer.json
"""
import sys, os, math, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "compiler"), HERE]
import numpy as np, tilegen as T, cost_dag as CD
from model_breakdown import sched

POINTS = [  # label, alg, n, b, form, CS-3 cycles (batch8 hw0 20261203T185335Z / batch9 20261203T192632Z)
    ("chol64 b8 unrolled", "chol", 64, 8, "outer", 60745), ("chol64 b8 unrolled", "chol", 64, 8, "row", 66370),
    ("chol128 b8 unrolled", "chol", 128, 8, "outer", 173592), ("chol128 b8 unrolled", "chol", 128, 8, "row", 196399),
    ("gemm64 b8 unrolled", "gemm", 64, 8, "outer", 15851), ("gemm64 b8 unrolled", "gemm", 64, 8, "row", 25274),
    ("lu128 b8 role", "lu", 128, 8, "outer", 196778), ("lu128 b8 role", "lu", 128, 8, "row", 241169),
    ("chol64 b4 unrolled", "chol", 64, 4, "outer", 63265), ("chol64 b4 unrolled", "chol", 64, 4, "row", 64478),
]
REPORT = [("chol128 b4 role", "chol", 128, 4, "outer", 294016), ("chol128 b4 role", "chol", 128, 4, "row", 297544),
          ("chol128 b8 role", "chol", 128, 8, "row", 223926)]

def decompose(K):
    """tile cost = base + n1*O1 + e1/R1 + n2*O2 + e2/R2: base = scalar statements, loops, sqrt"""
    sv = (T.O_DSD_2D, T.RATE_2D, T.O_DSD_1D, T.RATE_1D)
    def c(o2, r2, o1, r1):
        T.O_DSD_2D, T.RATE_2D, T.O_DSD_1D, T.RATE_1D = o2, r2, o1, r1; return T.cost(K)["cycles"]
    try:
        B = 1e15; base = c(0, B, 0, B)
        n2 = c(1, B, 0, B) - base; e2 = c(0, 1, 0, B) - base
        n1 = c(0, B, 1, B) - base; e1 = c(0, B, 0, 1) - base
    finally: T.O_DSD_2D, T.RATE_2D, T.O_DSD_1D, T.RATE_1D = sv
    return base, n1, e1, n2, e2

def build(alg, n, b, form):
    T.GEMM_FORM = form; S = sched(alg, n, b=b)
    S._dec = {k: decompose(K) for k, K in S.tiles.items()}
    return S

O1_0, R1_0 = 34.3, 0.498        # the constants before this fit
def predict(S, O2, R2, O1=None, R1=None):
    O1 = O1_0 if O1 is None else O1; R1 = R1_0 if R1 is None else R1
    for k, (base, n1, e1, n2, e2) in S._dec.items(): S.tile_cost[k] = base + n1 * O1 + e1 / R1 + n2 * O2 + e2 / R2
    kw = {k: v for k, v in CD.SILICON.items() if k != "TILE_SCALE"}
    return CD.simulate(S, **kw)

def main():
    form0 = T.GEMM_FORM
    pts = [(lab, form, build(alg, n, b, form), sil) for lab, alg, n, b, form, sil in POINTS]
    rep = [(lab, form, build(alg, n, b, form), sil) for lab, alg, n, b, form, sil in REPORT]
    T.GEMM_FORM = form0
    def rms(O2, R2, O1=None, R1=None): return float(np.sqrt(np.mean([math.log(predict(S, O2, R2, O1, R1) / sil) ** 2 for _, _, S, sil in pts])))
    old = rms(13.6, 1.141)
    # coordinate descent over the four statement constants (2-D first: the outer tiles; then 1-D: the row tiles)
    x = [13.6, 1.141, O1_0, R1_0]
    grids = [lambda v: np.linspace(max(1.0, v * 0.3), v * 3.0, 19), lambda v: np.linspace(v * 0.5, v * 1.8, 14),
             lambda v: np.linspace(max(1.0, v * 0.5), v * 1.8, 14), lambda v: np.linspace(v * 0.6, v * 1.6, 11)]
    for it in range(4):
        for i in range(4):
            cands = []
            for v in grids[i](x[i]):
                y = list(x); y[i] = float(v); cands.append((rms(*y), y))
            x = min(cands, key=lambda t: t[0])[1]
    O2, R2, O1, R1 = x; e = rms(*x)
    print(f"2-D: O_DSD {O2:.1f} RATE {R2:.3f}   1-D: O_DSD_1D {O1:.1f} RATE_1D {R1:.3f}   rms log err {e:.3f} (old constants: {old:.3f})")
    out = {"O_DSD_2D": round(float(O2), 1), "RATE_2D": round(float(R2), 3), "O_DSD_1D": round(float(O1), 1), "RATE_1D": round(float(R1), 3), "rms_log": e, "rms_log_old": old, "points": []}
    for tag, group in (("fit", pts), ("report", rep)):
        for lab, form, S, sil in group:
            m_old, m = predict(S, 13.6, 1.141), predict(S, O2, R2, O1, R1)
            print(f"  [{tag}] {lab:20s} {form:5s} silicon {sil:7d}  old {m_old:8.0f} ({100*(m_old/sil-1):+5.1f}%)  new {m:8.0f} ({100*(m/sil-1):+5.1f}%)")
            out["points"].append({"label": lab, "form": form, "silicon": sil, "old": round(m_old), "new": round(m), "set": tag})
    json.dump(out, open(os.path.join(HERE, "fit_outer.json"), "w"), indent=1)

if __name__ == "__main__": main()
