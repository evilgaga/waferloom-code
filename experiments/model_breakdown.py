"""Dense packages: where does the ~2x gap between the lean DAG model and CS-3 sit?  (2026-11-30)

For every dense package with a silicon number (batch2 / batch2b / batch3 reports, numbers as reported by the server),
rebuild the schedule the package was generated from, run the lean DAG model with per-PE buckets
(cost_dag.simulate(stats=...)) and print, for the PE that finishes last:
    work  = tile-kernel cycles (tilegen cost formulas)      task = task posts (TASK=30 each)
    seg   = per-wait overhead (0 in the lean set)           idle = time waiting for inputs / links
    posts = send posts
and the "implied tile slowdown" = (silicon - (model - work)) / work: the factor the tile kernels would have to be
slower by if the whole gap sat in the kernels.  Also the slowdown implied if the whole gap sat in idle+task.

Usage:  python experiments/model_breakdown.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "compiler"))
import numpy as np
import dataflow as DF, blockdag as BD, cost_dag as CD, layering as LY

LEAN = dict(HOP=10, LINK_W=1, TASK=30, relay=False, HOP_PT=5, contention=True)
KER = {"chol": ["chol", "trsmrt", "gemm", "syrk"], "gemm": ["gemm_add"], "lu": ["lu", "trsm_lu", "trsm_ru", "gemm_sub"]}   # gemm_sub added 2026-12-02 (was priced by the RATES fallback)

def sched(alg, n, b=8, layers=1, tree="binary", mode="mod", shift=(0, 2)):
    DF.LITE = False; nb = n // b
    g = {"chol": lambda: BD.cholesky_dag(nb, b), "gemm": lambda: BD.gemm_dag(nb, nb, nb, b), "lu": lambda: BD.lu_dag(nb, b)}[alg]()
    place = DF.placement("cyclic", 8, 8, nb)
    if layers > 1:
        g = LY.layer_reduce(g, layers, LY.tree_family(tree, layers), mode, b=b); place = LY.shifted_home(place, 8, 8, *shift)
    S = BD.schedule(g, 8, 8, place, b); BD.tiles_for(S, KER[alg], b)
    return S

# (label, schedule, silicon cycles, package, source of the silicon number)
CASES = [
    ("chol n=64 unrolled",   lambda: sched("chol", 64),   68444,  "chol_generic_cyclic_8x8_64_tiles_taskproto", "batch2 report (§24)"),
    ("chol n=128 unrolled",  lambda: sched("chol", 128),  200746, "chol_generic_cyclic_8x8_128_tiles_taskproto", "batch2 report (§24)"),
    ("chol n=64 2.5D c=4",   lambda: sched("chol", 64, layers=4), 70458, "chol_25d_c4_mod_s02_binary_8x8_64_tiles", "batch2b A3 (§28)"),
    ("gemm n=64 unrolled",   lambda: sched("gemm", 64),   25173,  "gemm_generic_cyclic_8x8_64_tiles", "batch3 B4 (§32)"),
    ("chol n=64 role",       lambda: sched("chol", 64),   78048,  "role_chol_8x8_64 (author patch)", "batch2b (§28/§30)"),
    ("chol n=128 role",      lambda: sched("chol", 128),  230814, "role_chol_8x8_128 (author patch)", "batch2b"),
    ("chol n=256 role",      lambda: sched("chol", 256),  813996, "role_chol_8x8_256 (author patch)", "batch2b F (§30)"),
    ("lu n=128 role",        lambda: sched("lu", 128),    241546, "role_lu_8x8_128", "batch2b"),
]

def main():
    rows = []
    print(f"{'case':22s} {'silicon':>8s} {'model':>8s} {'x':>5s} | last PE: {'work':>7s} {'task':>6s} {'posts':>6s} {'idle':>7s} | {'work%':>5s} | implied tile x | implied overhead x | ops on last PE")
    for label, mk, sil, pkg, src in CASES:
        S = mk(); st = {}
        m = CD.simulate(S, **LEAN, stats=st)
        pe = st["last_pe"]; b = st[pe]
        work, task, posts, idle, seg = b["work"], b["task"], b["posts"], b["idle"], b["seg"]
        nonwork = m - work
        tile_x = (sil - nonwork) / work if work else float("nan")
        ovh = idle + task + posts + seg
        ovh_x = (sil - work) / ovh if ovh else float("nan")
        # op mix on the last PE
        kinds = {}
        for s in S.steps:
            for name, flops, ins, outs in s.ops.get(pe, []):
                cyc = S.op_cycles(name, ins, outs, pe) if hasattr(S, "op_cycles") and S.op_cycles else flops
                kinds[name] = kinds.get(name, 0) + (cyc or 0)
        mix = ", ".join(f"{k} {v:,.0f}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]))
        print(f"{label:22s} {sil:>8,} {m:>8,.0f} {sil/m:>5.2f} | {work:>7,.0f} {task:>6,.0f} {posts:>6,.0f} {idle:>7,.0f} | {100*work/m:>4.0f}% | {tile_x:>14.2f} | {ovh_x:>18.2f} | {mix}")
        rows.append((label, sil, m, work, task, posts, idle, tile_x, ovh_x, pkg, src))
    # totals over all PEs: is the machine busy or waiting in the model?
    print("\nsum over the 64 PEs (model): work vs idle share")
    for label, mk, sil, pkg, src in CASES[:4]:
        S = mk(); st = {}; m = CD.simulate(S, **LEAN, stats=st)
        W = sum(v["work"] for k, v in st.items() if isinstance(k, tuple)); I = sum(v["idle"] for k, v in st.items() if isinstance(k, tuple))
        T = sum(v["task"] + v["posts"] for k, v in st.items() if isinstance(k, tuple))
        print(f"  {label:22s} makespan {m:>8,.0f}: busy {100*W/(64*m):4.0f}%  posts/tasks {100*T/(64*m):3.0f}%  waiting {100*I/(64*m):3.0f}%  (of 64 x makespan)")
    return rows

if __name__ == "__main__":
    main()
