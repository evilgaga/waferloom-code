"""One cost model for every kernel (2026-12-03).  Until now three constant sets ranked the candidates: cost_dag.SILICON
(dense, fit_outer.py), the calib2 constants (SpMV/SpMM, spmv_extract) and gemv_tree_search's own calibration (GEMV), so
"the lowest predicted cycles" meant three different things.  This fit puts all CS-3 points in one objective:

  model(S) = START + cost_dag.simulate(S, HOP, LINK_W, TASK, HOP_PT=5, contention, relay=False)

with ONE carrier constant set (HOP, LINK_W, TASK, START) and the kernel costs of each op from its own kernel model:
dense tiles tilegen (O_DSD_2D, RATE_2D, RATE_1D), sparse tiles sparse.py's constants scaled by one factor F_SPARSE,
GEMV matvec/add one rate.  Points: the ten batch8/batch9 dense pairs, the ten batch2b SpMV/SpMM packages
(fit_sparse.PKGS), the five f16 chain GEMV packages and the five batch11 dense points (EXTRA_DENSE) (gemv_tree_search.MEAS_F16_LEAN_CHAIN).
Objective: rms log error over the 25 points.  Writes experiments/fit_unified.json.
"""
import sys, os, math, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "compiler"), HERE]
import numpy as np, tilegen as T, cost_dag as CD, sparse as SP, reduce_tree as RT
import fit_outer as FO, fit_sparse as FS, gemv_tree_search as GT

# batch11 (CS-3, three runs each, median; outer tiles, synchronous receives): the search's picks and the b=8 A/B
EXTRA_DENSE = [("chol", 64, 4, "mirror_band", 72590), ("chol", 64, 8, "cyclic", 60874), ("chol", 128, 8, "mirror_band", 177257),
               ("lu", 64, 8, "cyclic", 51701), ("lu", 128, 8, "cyclic", 176756)]

def build_placed(alg, n, b, place):
    import dataflow as DF, blockdag as BD
    from model_breakdown import KER
    T.GEMM_FORM = "outer"; DF.LITE = False; nb = n // b
    g = {"chol": lambda: BD.cholesky_dag(nb, b), "lu": lambda: BD.lu_dag(nb, b)}[alg]()
    S = BD.schedule(g, 8, 8, DF.placement(place, 8, 8, nb), b); BD.tiles_for(S, KER[alg], b)
    S._dec = {k: FO.decompose(K) for k, K in S.tiles.items()}
    return S

def build_all():
    form0 = T.GEMM_FORM; pts = []
    for lab, alg, n, b, form, sil in FO.POINTS:
        pts.append(("dense", f"{lab} {form}", FO.build(alg, n, b, form), sil))
    for alg, n, b, place, sil in EXTRA_DENSE:
        pts.append(("dense", f"{alg}{n} b{b} {place} unrolled outer (batch11)", build_placed(alg, n, b, place), sil))
    T.GEMM_FORM = form0
    for name, pattern, N, tree, fmt, xp, ro, split, meas in FS.PKGS:
        S, _ = FS.rebuild(pattern, N, tree, fmt, xp, ro, split); pts.append(("sparse", name, S, meas))
    for (P, n), meas in GT.MEAS_F16_LEAN_CHAIN.items():
        pts.append(("gemv", f"gemv chain {P}x{P} n={n}", GT.one_column(P, n, RT.chain(0, P - 1, P // 2)), meas))
    return pts

NAMES = ["HOP", "LINK_W", "TASK", "START", "O_DSD_2D", "RATE_2D", "RATE_1D", "F_SPARSE", "R_GEMV"]
X0 = [5.0, 3.0, 60.0, 0.0, 77.1, 1.371, 0.548, 1.0, 0.185]
SPBASE = {k: getattr(SP, k) for k in FS.KEYS}

def predict(kind, S, x):
    HOP, LW, TASK, START, O2, R2, R1, FSP, RG = x
    if kind == "dense":
        for k, (base, n1, e1, n2, e2) in S._dec.items(): S.tile_cost[k] = base + n1 * 34.3 + e1 / R1 + n2 * O2 + e2 / R2
    elif kind == "sparse":
        for k in FS.KEYS: setattr(SP, k, SPBASE[k] * FSP)
    else:
        CD.RATES["matvec"] = RG; CD.RATES["add"] = RG
    return START + CD.simulate(S, HOP=HOP, LINK_W=LW, TASK=TASK, relay=False, HOP_PT=5, contention=True)

def rms(pts, x, kinds=None):
    e = [math.log(predict(k, S, x) / sil) for k, _, S, sil in pts if kinds is None or k in kinds]
    return float(np.sqrt(np.mean(np.square(e))))

def main():
    pts = build_all(); x = list(X0)
    print(f"{len(pts)} points; start rms {rms(pts, x):.3f} (dense {rms(pts, x, ('dense',)):.3f} sparse {rms(pts, x, ('sparse',)):.3f} gemv {rms(pts, x, ('gemv',)):.3f})")
    grids = {0: lambda v: [1, 2, 3, 5, 8, 10, 15, 20, 30, 45], 1: lambda v: [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4],
             2: lambda v: [5, 10, 20, 30, 45, 60, 90, 120], 3: lambda v: [0, 50, 100, 150, 200, 300, 400],
             4: lambda v: np.linspace(max(1, v * 0.5), v * 1.6, 9), 5: lambda v: np.linspace(v * 0.6, v * 1.5, 9),
             6: lambda v: np.linspace(v * 0.6, v * 1.5, 9), 7: lambda v: np.linspace(0.3, 2.0, 18), 8: lambda v: np.linspace(0.08, 0.4, 17)}
    for it in range(3):
        for i in range(len(x)):
            best = min(((rms(pts, x[:i] + [float(v)] + x[i + 1:]), float(v)) for v in grids[i](x[i])), key=lambda t: t[0])
            x[i] = best[1]
        print(f"  pass {it + 1}: rms {rms(pts, x):.3f}  " + " ".join(f"{n}={v:.3g}" for n, v in zip(NAMES, x)))
    out = {"constants": dict(zip(NAMES, x)), "rms_log": rms(pts, x), "rms_by_kind": {k: rms(pts, x, (k,)) for k in ("dense", "sparse", "gemv")}, "points": []}
    for kind, lab, S, sil in pts:
        m = predict(kind, S, x); out["points"].append({"kind": kind, "label": lab, "silicon": sil, "model": round(m)})
        print(f"  {kind:6s} {lab:46s} silicon {sil:8.0f}  model {m:8.0f}  ({100 * (m / sil - 1):+6.1f}%)")
    print("rms by kind:", {k: round(v, 3) for k, v in out["rms_by_kind"].items()})
    for k in FS.KEYS: setattr(SP, k, SPBASE[k])
    json.dump(out, open(os.path.join(HERE, "fit_unified.json"), "w"), indent=1)

if __name__ == "__main__": main()
