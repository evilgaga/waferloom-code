#!/usr/bin/env python3
"""batch13 (2026-12-03): TOP-K -- the cost model shortlists, CS-3 decides.  For every configuration of the results table
whose design space has real alternatives, the K=4 best distinct designs under the model are emitted as packages:
  dense (Cholesky, LU)   wc.py auto --top 4: designs differing in block size / placement / layers / carrier
  SpMV, SpMM             spmv_extract --save: top:1..4 over both reorders and both sources (extractor, enumeration)
  GEMV                   the K best distinct trees of the tree search (exhaustive at 8x8, local search at 16x16)
Every candidate list is ranked by ONE cost model, cost_dag.predict (experiments/fit_unified.py, 25 CS-3 points).
Each configuration directory holds topk.json (the model's rank and prediction per candidate) and one sub-directory
per candidate.  After the runs, pick_best.py takes the fastest measured candidate per configuration and reports the
model's rank of it.  Code generation as batch12 (SYNC_TAIL_SEND on).
  python3 regen.py [NAME ...]     python3 regen.py --list
"""
import os, sys, json, subprocess, time, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "hw"); PY = sys.executable; K = 4
W = lambda *a: [PY, f"{ROOT}/wc.py", *a]
MTX = os.path.join(ROOT, "experiments", "matrices")
def AUTO(alg, n, blocks):
    return [W("auto", "--alg", alg, "--grid", "8x8", "--n", str(n), "--blocks", blocks, "--layers", "1,2", "--arch", "hw", "--no-check", "--top", str(K), "--out", "{o}")]
def SPX(grid, n, pattern, N=1, dtype="f32"):
    c = [[PY, f"{ROOT}/spmv_extract.py", "--grid", grid, "--n", str(n), "--pattern", pattern, "--N", str(N), "--topk", str(K), "--save", "{o}/extract.json"]]
    c += [W("gen", "spmv", "--grid", grid, "--n", str(n), "--pattern", pattern, "--N", str(N), "--dtype", dtype,
            "--design", "{o}/extract.json:top:%d" % k, "--arch", "hw", "--out", "{o}/top%d" % k) for k in range(1, K + 1)]
    return c
def GEMV(grid, n):
    return [W("search", "gemv", "--grid", grid, "--n", str(n)), ("GEMV", grid, n)]
E = [("chol_8x8_64", AUTO("chol", 64, "4,8")), ("chol_8x8_128", AUTO("chol", 128, "8,16")),
     ("chol_8x8_256", AUTO("chol", 256, "8,16")),                          # server: > 3 min
     ("lu_8x8_64", AUTO("lu", 64, "4,8")), ("lu_8x8_128", AUTO("lu", 128, "8,16")),
     ("lu_8x8_256", AUTO("lu", 256, "8,16")),                              # server: > 3 min
     ("spmv_8x8_512_plaw12", SPX("8x8", 512, "plaw:12")), ("spmv_8x8_512_d05", SPX("8x8", 512, "elem:0.05")),
     ("spmv_8x8_512_rmat", SPX("8x8", 512, f"mtx:{ROOT}/experiments/sim7/matrices/rmat_512.mtx")),
     ("spmv_8x8_west0497", SPX("8x8", 497, f"mtx:{MTX}/west0497.mtx")),   # server: needs the SuiteSparse file
     ("spmv_8x8_dwt_512", SPX("8x8", 512, f"mtx:{MTX}/dwt_512.mtx")),     # server: needs the SuiteSparse file
     ("spmv_4x4_256_plaw12", SPX("4x4", 256, "plaw:12")), ("spmv_16x16_1024_plaw12", SPX("16x16", 1024, "plaw:12")),
     ("spmm_8x8_512_d05_N8_f16", SPX("8x8", 512, "elem:0.05", 8, "f16")), ("spmm_8x8_512_d05_N32_f16", SPX("8x8", 512, "elem:0.05", 32, "f16")),
     ("spmm_8x8_512_plaw12_N8_f16", SPX("8x8", 512, "plaw:12", 8, "f16")), ("spmm_8x8_512_plaw12_N32_f16", SPX("8x8", 512, "plaw:12", 32, "f16")),
] + [(f"gemv_8x8_{n}_f16", GEMV("8x8", n)) for n in (64, 128, 256, 512)] + [("gemv_16x16_256_f16", GEMV("16x16", 256))]

def gemv_cmds(grid, n, o):
    """the K best distinct trees of the tree search under the one model (RS.TOP, saved by `wc.py search gemv`)"""
    h = int(grid.split("x")[0]); res = json.load(open(f"{ROOT}/experiments/gemv_tree_search.json"))["results"][f"{h}x{h}_n{n}_hoppt5.0"]
    top = res["top"][:K]
    cmds = [W("gen", "gemv", "--grid", grid, "--n", str(n), "--tree", f"top:{k}", "--dtype", "f16", "--arch", "hw", "--out", f"{o}/top{k}") for k in range(1, len(top) + 1)]
    man = [{"rank": k, "package": f"top{k}", "predicted": d["predicted"]} for k, d in enumerate(top, 1)]
    return cmds, man

def run(name, cmds):
    o = os.path.join(OUT, name); os.makedirs(o, exist_ok=True); t = time.time(); log = []
    queue = list(cmds)
    while queue:
        c = queue.pop(0)
        if isinstance(c, tuple) and c[0] == "GEMV":         # expanded only now: it reads what the search just saved
            gc, man = gemv_cmds(c[1], c[2], o); queue = gc + queue
            json.dump({"rank_by": "cost_dag.predict (one model)", "candidates": man}, open(f"{o}/topk.json", "w"), indent=1)
            continue
        c = [x.replace("{o}", o) for x in c]; log.append(" ".join(shlex.quote(x) for x in c))
        r = subprocess.run(c, cwd=ROOT, capture_output=True, text=True)
        if r.returncode: print(f"FAIL {name}\n  " + "\n  ".join((r.stdout + r.stderr).strip().splitlines()[-6:])); return False
    if os.path.exists(f"{o}/extract.json") and not os.path.exists(f"{o}/topk.json"):
        top = json.load(open(f"{o}/extract.json"))["top"]
        json.dump({"rank_by": "cost_dag.predict (one model)", "candidates": [{"rank": int(k), "package": f"top{k}", **{x: d[x] for x in ("reorder", "source", "calib2")}} for k, d in top.items()]},
                  open(f"{o}/topk.json", "w"), indent=1)
    open(f"{o}/GEN_CMD.txt", "w").write("\n".join(log) + "\n")
    pk = sorted(os.path.join(o, d) for d in os.listdir(o) if os.path.exists(os.path.join(o, d, "layout.csl")))
    ck = subprocess.run(W("check", *pk), cwd=ROOT, capture_output=True, text=True); ok = ck.returncode == 0
    print(f"{'OK  ' if ok else 'LINT'} {name} ({time.time() - t:.0f}s): {len(pk)} candidates")
    if not ok: print("  " + "\n  ".join((ck.stdout + ck.stderr).strip().splitlines()[-6:]))
    return ok

if __name__ == "__main__":
    if "--list" in sys.argv: [print(n) for n, _ in E]; sys.exit()
    want = set(sys.argv[1:]); res = [run(n, c) for n, c in E if not want or n in want]
    sys.exit(0 if all(res) else 1)
