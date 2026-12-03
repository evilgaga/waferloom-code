"""Tile-kernel cost refit (2026-12-02): replaces the uniform TILE_SCALE=2.0 of cost_dag.SILICON with a formula.

Part 1 (tile1): the six single-PE packages of batch4 G3 (CS-3) give three distinct kernels -- chol b=8 3,534, chol b=16
10,479 (DSD hoisting on; 10,823 off), lu b=16 9,356.  The kernel body is priced with the measured pe_bench fits only
(1-D statements: v1_rowfmacs 34.3 + len/0.498; 2-D: v2_outer 13.6 + len/1.141); the residual is fitted with two terms,
a per-call constant and a per-sqrt constant, and checked leave-one-out.
Part 2 (--dense): the per-call constant measured on one PE also holds the package's own timing overhead (enable_tsc,
the first step task), which a schedule pays once and not per tile op.  So O_CALL is refit end to end on the nine dense
CS-3 points of fit_dense.py together with HOP, LINK_W and TASK, with TILE_SCALE fixed at 1.0.

Usage: python experiments/fit_tile.py [--dense [--calls 0,200,400]]
"""
import sys, os, math, itertools, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "compiler"))
import numpy as np, tilegen as T

TILE1 = {"chol8": (lambda: T.k_chol([(8, 8)]), 3534), "chol16": (lambda: T.k_chol([(16, 16)]), 10479),
         "lu16": (lambda: T.k_lu([(16, 16)]), 9356)}

def body_and_sqrt(K):
    """cost of the kernel body under TILE_COST='measured' with O_SQRT = O_CALL = 0, and its sqrt count"""
    s, c, form = T.O_SQRT, T.O_CALL, T.TILE_COST
    T.TILE_COST = "measured"; T.O_SQRT = 0.0; T.O_CALL = 0.0
    try:
        base = T.cost(K)["cycles"]; T.O_SQRT = 1.0; nsq = T.cost(K)["cycles"] - base
    finally: T.O_SQRT, T.O_CALL, T.TILE_COST = s, c, form
    return base, round(nsq)

def part1():
    rows = {n: (*body_and_sqrt(mk()), sil) for n, (mk, sil) in TILE1.items()}
    names = list(rows)
    def solve(ns):
        A = np.array([[1.0, rows[n][1]] for n in ns]); y = np.array([rows[n][2] - rows[n][0] for n in ns])
        return np.linalg.lstsq(A, y, rcond=None)[0]
    o_call, o_sqrt = solve(names)
    print(f"tile1 fit: O_CALL={o_call:.1f}  O_SQRT={o_sqrt:.1f}")
    for n in names:
        base, nsq, sil = rows[n]; T.TILE_COST = "lean"; lean = T.cost(TILE1[n][0]())["cycles"]; T.TILE_COST = "measured"
        loo = solve([m for m in names if m != n]); pl = base + loo[0] + loo[1] * nsq
        print(f"  {n:7s} silicon {sil:6d}  lean {lean:7.0f} (x{lean / sil:.2f})  measured {base + o_call + o_sqrt * nsq:7.0f} "
              f"(x{(base + o_call + o_sqrt * nsq) / sil:.3f})  leave-one-out x{pl / sil:.3f}")
    return o_call, o_sqrt

def part2(o_call_max):
    import dataflow as DF, cost_dag as CD
    sys.path.insert(0, os.path.dirname(__file__))
    from fit_dense import POINTS
    saved = T.O_CALL; T.O_CALL = 0.0
    scheds = [(label, mk(), sil) for label, mk, sil in POINTS]       # tile_cost cached with O_CALL = 0
    T.O_CALL = saved
    base = [dict(S.tile_cost) for _, S, _ in scheds]
    def set_call(c):
        for (_, S, _), b in zip(scheds, base): S.tile_cost.update({k: v + c for k, v in b.items()})
    CD.TILE_SCALE = 1.0; best = None
    calls = sorted({0, 50, 100, 200, 300, 400, 600, round(o_call_max)})
    if "--calls" in sys.argv: calls = [int(x) for x in sys.argv[sys.argv.index("--calls") + 1].split(",")]
    for C in calls:
        set_call(C)
        for HOP, LW, TASK in itertools.product((5, 10, 20, 30, 45, 60), (0.5, 1, 1.5, 2, 3), (10, 20, 30, 45, 60)):
            errs = [math.log(CD.simulate(S, HOP=HOP, LINK_W=LW, TASK=TASK, relay=False, HOP_PT=5, contention=True) / sil) for _, S, sil in scheds]
            rms = float(np.sqrt(np.mean(np.square(errs))))
            if best is None or rms < best[0]: best = (rms, C, HOP, LW, TASK)
        print(f"  O_CALL={C:4d}: best so far rms {best[0]:.3f} at {best[1:]}", flush=True)
    rms, C, HOP, LW, TASK = best; set_call(C)
    print(f"dense refit, TILE_SCALE=1: O_CALL={C} HOP={HOP} LINK_W={LW} TASK={TASK}  rms log err {rms:.3f}  (factor-2.0 fit on lean: 0.115 after the KER fix, 0.170 before)")
    out = {"O_CALL": C, "HOP": HOP, "LINK_W": LW, "TASK": TASK, "TILE_SCALE": 1.0, "rms_log": rms, "points": []}
    for label, S, sil in scheds:
        m = CD.simulate(S, HOP=HOP, LINK_W=LW, TASK=TASK, relay=False, HOP_PT=5, contention=True)
        print(f"  {label:26s} silicon {sil:8d}  model {m:8.0f}  x{m / sil:.2f}"); out["points"].append({"label": label, "silicon": sil, "model": round(m)})
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "fit_tile.json"), "w"), indent=1)

if __name__ == "__main__":
    oc, osq = part1()
    if "--dense" in sys.argv: part2(oc)
