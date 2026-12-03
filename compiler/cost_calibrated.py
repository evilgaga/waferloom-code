import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Calibrated dataflow cost (2026-11-10): fitted on five Cholesky measurements (CS-3 2D n=64 101,903; sim 2D
n=128 262,929, n=192 499,455; CS-3 2.5D n=64 119,904; sim 2.5D n=128 350,855), localgen kernels, RELAY lowering:
   cycles = sum over DF steps of [ max_hops * H + max_link_words * LINK + max_PE_kernel_cycles ]
   H = 233 cycles per hop (task activation + issue on a store-and-forward hop), LINK = 19.9 cycles per word
   on the busiest link (the software relay re-sends every word: ~20x the hardware link rate), kernel rates
   from pe_bench_v3 (dsrmap NT 1.07 c/flop at 8x8, trsm column form 2.6, scalar chol 26.3).
Fit quality: 0.98-1.09 on all five points.  The LINK term is what makes 2.5D lose on this lowering: its
distribution + Schur-reduction traffic concentrates on a few relay chains."""
import sys; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
H, LINK, WORDS = 233.0, 19.94, 64
RATES = {"gemm": 1.07, "syrk": 1.07, "trsm": 2.6, "trsmrt": 2.6, "chol": 26.3, "add": 1.0,
         # new primitives (GEMV, rank-1 Cholesky): PLACEHOLDERS until pe_bench_v4 (out_prims) is run
         "matvec": 1.1,      # DSR/@map like dsrmap GEMM: ~1 c/flop + 42/Nt issue
         "ger": 2.8,         # row-@fmacs class
         "scale": 15.0,      # one short vector op: issue-dominated (34 + Nt/0.5) / Nt flops
         "pivot": 40.0}      # sqrt + divide + one short vector op, per Nt flops
UNCALIBRATED = {"matvec", "ger", "scale", "pivot"}
HOP_OVERHEAD_SHORT = 233.0   # the per-hop constant was fitted on 64-word blocks; short (1-16 word) messages untested

def profile(S):
    prof = []
    for st in S.steps:
        hops = 0; link = {}
        for blk, src, axis, dests in st.comms:
            wb = S.words_of(blk) if hasattr(S, "words_of") else S.b * S.b
            for d in dests: hops = max(hops, abs(d[0]-src[0]) + abs(d[1]-src[1]))
            for sgn in (1, -1):
                far = [d for d in dests if ((d[1]-src[1]) if axis == "row" else (d[0]-src[0])) * sgn > 0]
                if not far: continue
                idx = src[1] if axis == "row" else src[0]
                f = (max if sgn > 0 else min)((d[1] if axis == "row" else d[0]) for d in far)
                for p in range(min(idx, f), max(idx, f)):
                    key = (axis, src[0] if axis == "row" else src[1], p); link[key] = link.get(key, 0) + wb
        per_pe = {pe: sum(flops * RATES.get(name, 1.0) for name, flops, ins, outs in ops) for pe, ops in st.ops.items()}
        prof.append((hops, max(link.values(), default=0), max(per_pe.values(), default=0)))
    return prof

def cost(S):
    p = profile(S)
    used = {name for st in S.steps for ops in st.ops.values() for name, *_ in ops}
    return {"cost": sum(h * H + l * LINK + w for h, l, w in p), "hops": sum(h for h, l, w in p),
            "link_words": sum(l for h, l, w in p), "kernel": sum(w for h, l, w in p),
            "uncalibrated_primitives": sorted(used & UNCALIBRATED)}

if __name__ == "__main__":
    import dataflow as DF; DF.LITE = False
    for n in (64, 128, 192):
        print(n, "2D", round(cost(DF.chol_2d(8, 8, n, 8))["cost"]), "2.5D", round(cost(DF.chol_25d(8, 8, n, 8, 2, 2))["cost"]))
