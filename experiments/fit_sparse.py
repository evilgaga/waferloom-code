"""experiments/fit_sparse.py -- calibrate the sparse tile constants against the batch-2b CS-3 measurements.
For each measured SpMV/SpMM package the schedule is rebuilt (same seed, pattern, tree, cut, reorder, format) and the
lean DAG model (the model.json 'predicted_cycles' path: cost_dag.simulate(S, 10, 1, 30, HOP_PT=5, contention)) is
evaluated with the sparse constants scaled by a factor f; f* is the factor at which the model equals the measurement
(bisection).  Communication constants are the dense-calibrated ones and are held fixed."""
import os as _os, sys; _ROOT = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")); sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/compiler")
import numpy as np, sparse as SP, cost_dag as CD
# (name, pattern, N, tree, fmt, xp, reorder, split, measured CS-3 cycles [batch2b results_v1/results_hw.csv via the 2026-11-28 report])
PKGS = [
    ("spmv_csr_8x8_512_d05_binary",            "elem:0.05", 1, "binary", "csr",  1, "none",     "uniform", 12383),
    ("spmv_csr_8x8_512_band3_binary",          "eband:3",   1, "binary", "csr",  1, "none",     "uniform", 18170),
    ("spmv_dia_8x8_512_band3_binary",          "eband:3",   1, "binary", "dia",  1, "none",     "uniform",  2051),
    # the three plaw12 packages were built with the pre-calibration model, which chose coo for all 64 tiles (sparse.json
    # format_mix); the fit uses the formats the silicon ran, so "coo" rather than today's "auto"
    ("spmv_auto_8x8_512_plaw12_binary",        "plaw:12",   1, "binary", "coo",  1, "none",     "uniform", 11555),
    ("spmv_auto_8x8_512_plaw12_binary_nnz",    "plaw:12",   1, "binary", "coo",  1, "none",     "nnz",      9087),
    ("spmv_auto_8x8_512_plaw12_binary_snake_nnz", "plaw:12", 1, "binary", "coo", 1, "nnzsnake", "nnz",     7238),
    ("spmm_csr_8x8_512_d05_N8_binary",         "elem:0.05", 8, "binary", "csr",  1, "none",     "uniform", 21618),
    ("spmm_csr_8x8_512_d05_N8_binary_xp2",     "elem:0.05", 8, "binary", "csr",  2, "none",     "uniform", 26782),
    ("spmm_coo_8x8_512_d05_N8_chain_xp4",      "elem:0.05", 8, "chain",  "coo",  4, "none",     "uniform", 23470),
    ("spmm_auto_8x8_512_mix_N8_binary",        "mix:0.02:4", 8, "binary", "coo",  1, "none",    "uniform", 40124),   # built as csr 8 / coo 56
]
KEYS = ["SPMV_CYC_PER_NZ", "SPMV_COO_PER_NZ", "SPMM_CYC_PER_NZ", "SPMV_ROW", "DIA_SETUP", "DIA_VEC"]
BASE = {k: getattr(SP, k) for k in KEYS}


def lean(S): return CD.simulate(S, 10, 1, 30, relay=False, HOP_PT=5, contention=True)


def with_factor(f, keys=KEYS):
    for k in KEYS: setattr(SP, k, BASE[k] * (f if k in keys else 1.0))


def rebuild(pattern, N, tree, fmt, xp, reorder, split, h=8, w=8, n=512):
    A = SP.sparse_matrix(n, pattern, seed=0)
    r = SP.spmv_search(h, w, A, N, (tree,), (fmt,), (xp,), (reorder,), (split,))[0]
    return r["S"], r


if __name__ == "__main__":
    rows = []
    for name, pattern, N, tree, fmt, xp, reorder, split, meas in PKGS:
        with_factor(1.0); S, r = rebuild(pattern, N, tree, fmt, xp, reorder, split)
        m1 = lean(S); S0 = CD.simulate(S, 10, 1, 30, relay=False, HOP_PT=5, contention=True)
        # tile-only part: constants -> 0
        with_factor(0.0); m0 = lean(S); with_factor(1.0)
        lo, hi = 0.0, 64.0
        for _ in range(40):
            mid = (lo + hi) / 2; with_factor(mid)
            if lean(S) < meas: lo = mid
            else: hi = mid
        with_factor(1.0)
        rows.append((name, fmt if fmt != "auto" else r["mix"], meas, m1, m0, (lo + hi) / 2))
        print(f"{name:46s} fmt {str(rows[-1][1]):28s} CS-3 {meas:6d}  model {m1:7.0f} (comm-only {m0:6.0f})  ratio {meas / m1:4.2f}  factor on tile constants f* = {(lo + hi) / 2:5.2f}")
    print("\nconstants now:", BASE)
