"""One cost model for every kernel (2026-12-03).  Until now three constant sets ranked the candidates: cost_dag.SILICON
(dense, fit_outer.py), the calib2 constants (SpMV/SpMM, spmv_extract) and gemv_tree_search's own calibration (GEMV), so
"the lowest predicted cycles" meant three different things.  This fit puts all CS-3 points in one objective:

  model(S) = START + cost_dag.simulate(S, HOP, LINK_W, TASK, HOP_PT=5, contention, relay=False)

with ONE carrier constant set (HOP, LINK_W, TASK, START) and the kernel costs of each op from its own kernel model:
dense tiles tilegen (O_DSD_2D, RATE_2D, RATE_1D), sparse tiles sparse.py's constants scaled by one factor F_SPARSE,
GEMV matvec/add one rate.  Points: the ten batch8/batch9 dense pairs, the ten batch2b SpMV/SpMM packages
(fit_sparse.PKGS), the five f16 chain GEMV packages and the five batch11 dense points (EXTRA_DENSE) (gemv_tree_search.MEAS_F16_LEAN_CHAIN).
Objective: rms log error over the 25 points.  Writes experiments/fit_unified.json.
2026-12-05: the ten application points of batch21 (SDK 2.10 simulator, within 0.92-1.05 of CS-3) join the same
objective as steady-state cycles per time step, predicted by the same simulate() on one and two unrolled bodies; their
tile kernels add the two constants of a flat sweep over a halo frame (tilegen.O_DSD_FLAT, RATE_FLAT), fitted here with
all the others instead of on the applications alone.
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

SC0 = {"O_SCALAR": 26.3, "O_TERM": 4.0}          # the scalar constants every _dec base was computed with

def scalar_counts(K):
    """(statements, extra terms) the scalar path of K pays per execution, in the form the emitter chooses"""
    form = T.choose_form(K); sv = (T.O_SCALAR, T.O_TERM)
    def c(os_, ot):
        T._FORM_OVERRIDE = form; T.O_SCALAR, T.O_TERM = os_, ot
        try: return T.cost(K)["cycles"]
        finally: T._FORM_OVERRIDE = None
    try:
        T.O_SCALAR, T.O_TERM = SC0["O_SCALAR"], SC0["O_TERM"]; b = c(0.0, 0.0); return (c(1.0, 0.0) - b, c(0.0, 1.0) - b)
    finally: T.O_SCALAR, T.O_TERM = sv

def build_all():
    form0 = T.GEMM_FORM; pts = []
    for lab, alg, n, b, form, sil in FO.POINTS:
        pts.append(("dense", f"{lab} {form}", FO.build(alg, n, b, form), sil))
    for alg, n, b, place, sil in EXTRA_DENSE:
        pts.append(("dense", f"{alg}{n} b{b} {place} unrolled outer (batch11)", build_placed(alg, n, b, place), sil))
    for kind, _, S, _ in pts:
        if kind == "dense": S._sc = {k: scalar_counts(K) for k, K in S.tiles.items()}
    T.GEMM_FORM = form0
    for name, pattern, N, tree, fmt, xp, ro, split, meas in FS.PKGS:
        S, _ = FS.rebuild(pattern, N, tree, fmt, xp, ro, split); pts.append(("sparse", name, S, meas))
    for (P, n), meas in GT.MEAS_F16_LEAN_CHAIN.items():
        pts.append(("gemv", f"gemv chain {P}x{P} n={n}", GT.one_column(P, n, RT.chain(0, P - 1, P // 2)), meas))
    for app, h, w, t, meas in APPS:
        pts.append(("app", f"{app} {h}x{w} t{t} (per step, batch21 sim)", build_app(app, h, w, t), meas))
    return pts

# batch21 (2026-12-05, SDK 2.10 simulator): steady-state cycles per time step, (2T - T) / T, lowering "cur"
APPS = [("heateq9pt", 4, 6, 2, 496.0), ("heateq9pt", 8, 8, 4, 600.5), ("heateq9pt", 8, 8, 8, 1199.5), ("heateq9pt", 8, 8, 16, 3435.0),
        ("grayscott", 2, 2, 4, 1941.0), ("grayscott", 4, 4, 4, 2029.0), ("grayscott", 4, 4, 8, 5097.0),
        ("swe", 8, 8, 1, 601.0), ("swe", 2, 2, 4, 1465.5), ("swe", 8, 8, 4, 1744.0)]

def build_app(app, h, w, t):
    """one and two unrolled bodies of the application, with each tile cost split as base + n * O_FLAT + e / R_FLAT"""
    import stencil_eq as SE, dataflow as DF
    f0, p0, m0, pl0 = T.KERNEL_FORM, SE.PAIR_SUMS, T.VECTOR_MINMAX, SE.PLACE
    T.KERNEL_FORM, SE.PAIR_SUMS, T.VECTOR_MINMAX = "auto", "off", False          # the code batch21 measured
    SE.PLACE = "plain"                                                           # batch21 ran the identity placement (fold: 2026-12-06)
    try:
        A = {"heateq9pt": SE.heateq9pt, "grayscott": SE.gray_scott, "swe": SE.swe}[app]()
        S, _, _ = SE.build(A, h, w, t, t, 2)
        dec = {}
        KEYS = ("O_DSD_FLAT", "RATE_FLAT", "O_SCALAR", "O_TERM"); sv = {k: getattr(T, k) for k in KEYS}
        for k, K in S.tiles.items():
            form = T.choose_form(K)
            def c(**kw):
                for kk in KEYS: setattr(T, kk, 1e30 if kk == "RATE_FLAT" else 0.0)
                for kk, v in kw.items(): setattr(T, kk, v)
                T._FORM_OVERRIDE = form
                try: return T.cost(K)["cycles"]
                finally: T._FORM_OVERRIDE = None
            b = c(); dec[k] = (b, c(O_DSD_FLAT=1.0) - b, c(RATE_FLAT=1.0) - b, c(O_SCALAR=1.0) - b, c(O_TERM=1.0) - b)
        for kk, v in sv.items(): setattr(T, kk, v)
    finally: T.KERNEL_FORM, SE.PAIR_SUMS, T.VECTOR_MINMAX, SE.PLACE = f0, p0, m0, pl0
    U1, U2 = DF.unroll(S, 1), DF.unroll(S, 2)
    return (S, U1, U2, dec)

NAMES = ["HOP", "LINK_W", "TASK", "START", "O_DSD_2D", "RATE_2D", "RATE_1D", "F_SPARSE", "R_GEMV", "O_FLAT", "R_FLAT", "O_SCALAR", "O_TERM"]
X0 = [5.0, 3.0, 60.0, 0.0, 77.1, 1.371, 0.548, 1.0, 0.185, 34.3, 0.506, 26.3, 4.0]
SPBASE = {k: getattr(SP, k) for k in FS.KEYS}

def predict(kind, S, x):
    HOP, LW, TASK, START, O2, R2, R1, FSP, RG, OF, RF, OS, OT = x
    if kind == "app":
        S0, U1, U2, dec = S
        for k, (base, nf, ef, ns, nt) in dec.items(): S0.tile_cost[k] = base + nf * OF + ef / RF + ns * OS + nt * OT
        kw = dict(HOP=HOP, LINK_W=LW, TASK=TASK, relay=False, HOP_PT=5, contention=True)
        return (CD.simulate(U2, **kw) - CD.simulate(U1, **kw)) / 2                      # two time steps per body
    if kind == "dense":
        for k, (base, n1, e1, n2, e2) in S._dec.items():
            ns, nt = S._sc.get(k, (0.0, 0.0))
            S.tile_cost[k] = base + n1 * 34.3 + e1 / R1 + n2 * O2 + e2 / R2 + ns * (OS - SC0["O_SCALAR"]) + nt * (OT - SC0["O_TERM"])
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
    print(f"{len(pts)} points; start rms {rms(pts, x):.3f} (dense {rms(pts, x, ('dense',)):.3f} sparse {rms(pts, x, ('sparse',)):.3f} gemv {rms(pts, x, ('gemv',)):.3f} app {rms(pts, x, ('app',)):.3f})")
    grids = {0: lambda v: [1, 2, 3, 5, 8, 10, 15, 20, 30, 45], 1: lambda v: [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4],
             2: lambda v: [5, 10, 20, 30, 45, 60, 90, 120], 3: lambda v: [0, 50, 100, 150, 200, 300, 400],
             4: lambda v: np.linspace(max(1, v * 0.5), v * 1.6, 9), 5: lambda v: np.linspace(v * 0.6, v * 1.5, 9),
             6: lambda v: np.linspace(v * 0.6, v * 1.5, 9), 7: lambda v: np.linspace(0.3, 2.0, 18), 8: lambda v: np.linspace(0.08, 0.4, 17),
             9: lambda v: [10, 20, 30, 40, 50, 60, 80, 100], 10: lambda v: [0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0],
             11: lambda v: [1, 2, 4, 8, 12, 16, 20, 26.3], 12: lambda v: [0.5, 1, 2, 3, 4, 6]}
    # resumable (2026-12-05): with the application points one pass takes several minutes; the state after every
    # parameter goes to fit_unified_state.json and `--resume` continues from it
    import time
    st_path = os.path.join(HERE, "fit_unified_state.json"); budget = float(os.environ.get("FIT_BUDGET_S", "1e9")); t0 = time.time()
    it0, i0 = 0, 0
    if "--resume" in sys.argv and os.path.exists(st_path):
        st = json.load(open(st_path)); x, it0, i0 = st["x"], st["it"], st["i"]
    for it in range(it0, 3):
        for i in range(i0 if it == it0 else 0, len(x)):
            if time.time() - t0 > budget:
                json.dump({"x": x, "it": it, "i": i}, open(st_path, "w")); print(f"  paused at pass {it + 1} parameter {NAMES[i]}"); return
            best = min(((rms(pts, x[:i] + [float(v)] + x[i + 1:]), float(v)) for v in grids[i](x[i])), key=lambda t: t[0])
            x[i] = best[1]
        print(f"  pass {it + 1}: rms {rms(pts, x):.3f}  " + " ".join(f"{n}={v:.3g}" for n, v in zip(NAMES, x)))
    json.dump({"x": x, "it": 3, "i": 0}, open(st_path, "w"))
    out = {"constants": dict(zip(NAMES, x)), "rms_log": rms(pts, x), "rms_by_kind": {k: rms(pts, x, (k,)) for k in ("dense", "sparse", "gemv", "app")}, "points": []}
    for kind, lab, S, sil in pts:
        m = predict(kind, S, x); out["points"].append({"kind": kind, "label": lab, "silicon": sil, "model": round(m)})
        print(f"  {kind:6s} {lab:46s} silicon {sil:8.0f}  model {m:8.0f}  ({100 * (m / sil - 1):+6.1f}%)")
    print("rms by kind:", {k: round(v, 3) for k, v in out["rms_by_kind"].items()})
    for k in FS.KEYS: setattr(SP, k, SPBASE[k])
    json.dump(out, open(os.path.join(HERE, "fit_unified.json"), "w"), indent=1)

if __name__ == "__main__": main()
