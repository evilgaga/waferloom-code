import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
Which GEMM variant does the cost model v1 pick, per shape and per group size?
Expected (consistency check with WaferLLM): large square GEMM on a large group ->
meshgemm.  New information: where allgather / summa / cannon still win, and why
(memory, routes, latency).
"""
import sys
from costmodel_v1 import HW, VARIANTS, gemm_variant_cost, best_variant


def fmt(c):
    return "   inf" if c == float("inf") else f"{c:9.3g}"


def main():
    hw = HW()
    if len(sys.argv) > 1:
        hw.beta = float(sys.argv[1])
    print(f"cost model v1: alpha={hw.alpha} beta={hw.beta} gamma={hw.gamma} link={hw.link} "
          f"mem={hw.mem} words/PE routes={hw.routes}\n")
    shapes = [("square 1024", 1024, 1024, 1024), ("square 4096 (LLM E dim)", 4096, 4096, 4096),
              ("square 16384", 16384, 16384, 16384),
              ("skinny K  4096x128x4096", 4096, 128, 4096), ("tall   4096x4096x128", 4096, 4096, 128)]
    for name, m, k, n in shapes:
        print(f"=== {name} (m={m}, k={k}, n={n}) ===")
        print(f"   {'N':>3s} | " + " | ".join(f"{v:>9s}" for v in VARIANTS) + " | best       | why the others lose")
        for N in (16, 32, 64, 128, 256, 512):
            best, rows = best_variant(m, k, n, N, hw)
            cells = " | ".join(fmt(rows[v][0]) for v in VARIANTS)
            why = []
            for v in VARIANTS:
                d = rows[v][1]
                if not d["feasible"]:
                    why.append(f"{v}:" + ("mem" if d["mem"] > hw.mem else "") + ("routes" if d["routes"] > hw.routes else "") + ("dims<N" if min(m, k, n) < N else ""))
            if rows[best][0] == float("inf"):
                best = "NONE"
            print(f"   {N:3d} | {cells} | {best:10s} | {' '.join(why)}")
        print()
    # breakdown of one interesting case
    print("breakdown, square 4096 on N=64 and N=512:")
    for N in (64, 512):
      for v in VARIANTS:
        c, d = gemm_variant_cost(v, 4096, 4096, 4096, N, hw)
        print(f"   N={N:3d} {v:9s} cost={fmt(c)} compute={d['compute']:9.0f} comm={d['comm']:9.0f} "
              f"mem/PE={d['mem']:7.0f} routes={d['routes']:2d} feasible={d['feasible']}")


if __name__ == "__main__":
    main()
