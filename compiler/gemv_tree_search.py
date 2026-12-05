import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Search the GEMV column-reduction tree (algorithm-layer bracketing x mapping-layer placement, reduce_tree.py)
with the DAG cost model (cost_dag.simulate) calibrated for the LEAN carrier.

1. calibrate: fit (HOP, LINK_W, TASK, START, matvec rate) of the DAG model on the five CS-3 measurements of the
   unrolled single-chain GEMV (f16; 8x8 n = 64/128/256/512 and 256^2 n = 4096), all chain schedules.
2. search:  8x8   -- exhaustive over all 328,010 interval (shape, placement) trees + the named families
            256^2 -- named families (chain, two-level g, binary, K-ary, HPDC pre-order) + local search
3. report the best tree per size, its predicted cycles, and the predictions for WaferLLM's two-tree, the single
   chain and the binary tree so the ranking can be checked against the CS-3 runs.
"""
import sys, os, json, math, random, time; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, dataflow as DF, reduce_tree as RT, cost_dag as CD
DF.LITE = False

MEAS_F16_LEAN_CHAIN = {(8, 64): 415, (8, 128): 510, (8, 256): 832, (8, 512): 1984, (256, 4096): 10802}
MEAS_WAFERLLM_F16 = {(8, 64): 238.6, (8, 128): 318.4, (8, 256): 635.4, (8, 512): 1752.3, (256, 4096): 1424.1}


HOP_PT = 5.0     # per-hop pass-through latency (fabric constant, NOT calibrated: the 256^2 binary-tree run will fix it)

def simulate(S, HOP, LINK_W, TASK, START, rate, relay=False, hop_pt=None):
    CD.RATES["matvec"] = rate; CD.RATES["add"] = rate
    return START + CD.simulate(S, HOP=HOP, LINK_W=LINK_W, TASK=TASK, relay=relay, HOP_PT=HOP_PT if hop_pt is None else hop_pt, contention=True)


import reduce_tree_search as RS
MAX_Q = RS.MAX_Q; feasible = RS.queue_feasible; mixed_radix = RS.mixed_radix; named_families = RS.named_families   # moved to reduce_tree_search (2026-12-01)


def one_column(P, n, tree):
    """search/calibration schedules use a single column (columns are identical and independent)"""
    return RT.gemv_tree(P, 1, n, n // P, tree)


def calibrate():
    """the one model (2026-12-03): the GEMV search ranks trees with cost_dag's constants (experiments/fit_unified.py),
    not a fit of its own; the previous per-GEMV fit is calibrate_own()"""
    return dict(HOP=CD.SILICON["HOP"], LINK_W=CD.SILICON["LINK_W"], TASK=CD.SILICON["TASK"], START=CD.START, rate=CD.RATES["matvec"])


def calibrate_own():
    pts = {k: one_column(k[0], k[1], RT.chain(0, k[0] - 1, k[0] // 2)) for k in MEAS_F16_LEAN_CHAIN}
    best = None
    for rate in (0.15, 0.185, 0.22, 0.26):
        for LINK in (0.5, 1.0, 1.5, 2.0, 3.0):
            for HOP in (10, 20, 30, 45, 60, 80):
                for TASK in (10, 20, 30, 45, 60):
                    for START in (0, 100, 150, 200, 250):
                        errs = [math.log(simulate(S, HOP, LINK, TASK, START, rate) / MEAS_F16_LEAN_CHAIN[k]) for k, S in pts.items()]
                        rms = float(np.sqrt(np.mean(np.square(errs))))
                        if best is None or rms < best[0]: best = (rms, HOP, LINK, TASK, START, rate)
    rms, HOP, LINK, TASK, START, rate = best
    print(f"lean-carrier DAG fit on 5 CS-3 f16 unrolled-chain GEMV points: HOP={HOP} LINK_W={LINK} TASK={TASK} START={START} "
          f"matvec rate={rate} c/flop  rms log err {rms:.3f}")
    for k, S in pts.items():
        p = simulate(S, HOP, LINK, TASK, START, rate)
        print(f"  {k[0]}x{k[0]} n={k[1]:5d}: measured {MEAS_F16_LEAN_CHAIN[k]:6.0f}  predicted {p:7.0f}  x{p / MEAS_F16_LEAN_CHAIN[k]:.2f}")
    return dict(HOP=HOP, LINK_W=LINK, TASK=TASK, START=START, rate=rate)


def search(P, n, c, exhaustive=False, local_iters=4000, seed=0, hop_pt=None, splits=(1,)):
    """GEMV wrapper of reduce_tree_search.search: the cost of a tree is the DAG model of one column of the GEMV
    with that tree (a SplitTree when splits holds 2: the double tree, R13)."""
    B = n // P
    cost = lambda t: simulate(one_column(P, n, t), c["HOP"], c["LINK_W"], c["TASK"], c["START"], c["rate"], hop_pt=hop_pt)
    return RS.search(P, cost, B, exhaustive=exhaustive, local_iters=local_iters, seed=seed, splits=splits)


_tree_json = RS.tree_json


if __name__ == "__main__":
    c = calibrate()
    out = {"calibration": c, "results": {}}
    for P, n, exhaustive, hop_pt in ((8, 64, True, 5.0), (8, 512, True, 5.0), (256, 4096, False, 1.0), (256, 4096, False, 5.0), (256, 4096, False, 20.0), (256, 4096, False, 45.0)):
        print(f"\n== P={P} n={n} (partial = {n // P} words, f16 lean carrier, pass-through hop latency HOP_PT={hop_pt}) ==")
        name, t, v, rows = search(P, n, c, exhaustive=exhaustive, hop_pt=hop_pt, splits=(1, 2))
        fam = named_families(P, n // P)
        if P > 16: fam.update(mixed_radix(P))
        fam.update(RS.split_families(dict(fam), 2))
        for k in sorted(rows, key=rows.get)[:14]: print(f"  {k:18s} {rows[k]:8.0f}   {fam[k].stats()}")
        print(f"  BEST: {name}: {v:.0f} cycles   stats {t.stats()}")
        print(f"        bracketing {t.bracketing() if P <= 16 else '(P=256: see json)'}")
        wl = MEAS_WAFERLLM_F16.get((P, n)); lean = MEAS_F16_LEAN_CHAIN.get((P, n))
        if wl: print(f"        measured: our lean chain {lean}, WaferLLM hand-written {wl}")
        out["results"][f"{P}x{P}_n{n}_hoppt{hop_pt}"] = {"best": name, "predicted": v, "stats": t.stats(), "bracketing": t.bracketing(),
                                           "families": rows, "measured_lean_chain": lean, "measured_waferllm": wl}
        out["results"][f"{P}x{P}_n{n}_hoppt{hop_pt}"]["tree"] = _tree_json(t)
    json.dump(out, open(f"{_ROOT}/experiments/gemv_tree_search.json", "w"), indent=1)

