import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, "."))
"""PE-level cost model for the local dense kernels (layer 0 of the IR).

    cycles(formulation, shape) = sum over emitted DSD ops (O_dsd + elements / rate)
                               + loop iterations * O_loop + scalar flops * O_scalar

Four constants, all to be fitted from the single-PE benchmarks (gen_pe_bench.py):
    O_dsd    issue overhead of one DSD operation (cycles)
    rate     elements per cycle inside a DSD op (fp32)
    O_loop   per-iteration overhead of a CSL while loop
    O_scalar cycles per scalar fp32 multiply-add
Placeholders below are guesses; fit() replaces them.  The point of the model is the SHAPE
dependence: gamma(bm, bk, bn) = min over formulations / flops is not a constant.
"""
import json, glob, math

K = {"O_dsd": 12.0, "rate": 1.0, "O_loop": 4.0, "O_scalar": 6.0}

# Fitted on SDK 1.4.0 wse3 simulator (2026-11-06, 24 points): cycles = ops*O_dsd + elements/rate
FIT = {"v1_rowfmacs": {"O_dsd": 34.3, "rate": 0.498}, "v2_outer": {"O_dsd": 13.6, "rate": 1.141},
       "v3_rowdot": {"O_dsd": 25.0, "rate": 1.141}, "v4_scalar": {"O_scalar": 26.3}}


def gamma_v2(bm, bn):
    """cycles/flop of the outer-product formulation: 2*bk*(O_dsd + bm*bn/rate) / (2*bm*bk*bn)
    = 1/rate + O_dsd/(bm*bn): depends only on the C-tile area.  8x8 -> 1.09, 32x32 -> 0.89."""
    return 1 / FIT["v2_outer"]["rate"] + FIT["v2_outer"]["O_dsd"] / (bm * bn)


def cycles(variant, bm, bk, bn, k=K):
    if variant == "v1_rowfmacs":
        ops = bm * bk; length = bn; loops = bm + bm * bk
        return ops * (k["O_dsd"] + length / k["rate"]) + loops * k["O_loop"]
    if variant == "v2_outer":
        ops = 2 * bk; length = bm * bn; loops = bk
        return ops * (k["O_dsd"] + length / k["rate"]) + loops * k["O_loop"]
    if variant == "v3_rowdot":
        return bm * (k["O_dsd"] + bk * bn / k["rate"]) + bm * bk * (k["O_dsd"] + bn / k["rate"]) + (bm + bm * bk) * k["O_loop"]
    if variant == "v4_scalar":
        return bm * bk * bn * k["O_scalar"] + (bm + bm * bk + bm * bk * bn) * k["O_loop"]
    raise ValueError(variant)


def best(bm, bk, bn, k=K):
    cand = {v: cycles(v, bm, bk, bn, k) for v in ("v1_rowfmacs", "v2_outer", "v3_rowdot", "v4_scalar")}
    v = min(cand, key=cand.get)
    return v, cand[v], cand[v] / (2 * bm * bk * bn)


def fit(result_dir=_ROOT + "/pe_bench/pe_bench_v4/out"):
    """least-squares fit of the four constants from result.json files (cycles_per_tile)."""
    import numpy as np
    rows, ys = [], []
    for f in glob.glob(f"{result_dir}/*/result.json"):
        cfg = json.load(open(f.replace("result.json", "cfg.json"))); r = json.load(open(f))
        v, bm, bk, bn = cfg["variant"], cfg["bm"], cfg["bk"], cfg["bn"]
        # linear in (O_dsd, 1/rate, O_loop, O_scalar): coefficients
        if v == "v1_rowfmacs": coef = (bm * bk, bm * bk * bn, bm + bm * bk, 0)
        elif v == "v2_outer": coef = (2 * bk, 2 * bk * bm * bn, bk, 0)
        elif v == "v3_rowdot": coef = (bm + bm * bk, bm * bk * bn + bm * bk * bn, bm + bm * bk, 0)
        else: coef = (0, 0, bm + bm * bk + bm * bk * bn, bm * bk * bn)
        rows.append(coef); ys.append(r["cycles_per_tile"])
    if not rows:
        return None
    X = np.array(rows, float); y = np.array(ys, float)
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {"O_dsd": sol[0], "rate": 1 / sol[1] if sol[1] > 0 else float("inf"), "O_loop": sol[2], "O_scalar": sol[3], "n": len(rows)}


if __name__ == "__main__":
    fitted = fit()
    k = fitted if fitted else K
    print("constants:", {a: round(b, 3) if isinstance(b, float) else b for a, b in k.items()}, "(placeholders)" if not fitted else "(fitted)")
    print(f"{'shape':>12s}  {'best':12s} {'cyc/tile':>9s} {'gamma':>7s}   v1 v2 v3 v4 (cycles/flop)")
    for (bm, bk, bn) in ((8, 8, 8), (16, 16, 16), (32, 32, 32), (4, 8, 64), (8, 64, 8), (2, 32, 128), (8, 512, 8), (64, 8, 64)):
        v, c, g = best(bm, bk, bn, k)
        per = " ".join(f"{cycles(vv, bm, bk, bn, k) / (2 * bm * bk * bn):5.2f}" for vv in ("v1_rowfmacs", "v2_outer", "v3_rowdot", "v4_scalar"))
        print(f"{bm:3d}x{bk:3d}x{bn:3d}  {v:12s} {c:9.0f} {g:7.2f}   {per}")
