#!/usr/bin/env python3
"""batch10 (2026-12-03): every Table 3 / Figure 7 kernel regenerated through the full workflow, with no hand-fixed choice.
Each package is produced by a SEARCH entry point (wc.py auto, wc.py gen gemv --tree searched, spmv_extract --save +
gen spmv --design, tensor_stmt gen, stencil_eq --kernel-form auto, gen stencil --mapping column).  The exact command is
written to <pkg>/GEN_CMD.txt and every package is checked with the numpy executor (inside gen) and `wc.py check` (lint).

  python3 regen.py            all entries (role_chol n=256 takes > 3 min)
  python3 regen.py NAME ...   only these
  python3 regen.py --list
"""
import os, sys, subprocess, time, json, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "hw"); PY = sys.executable
W = lambda *a: [PY, f"{ROOT}/wc.py", *a]
SE = lambda *a: [PY, f"{ROOT}/stencil_eq.py", *a]
TS = lambda *a: [PY, f"{ROOT}/tensor_stmt.py", "gen", *a]
AUTO = lambda alg, n, blocks, extra=(): W("auto", "--alg", alg, "--grid", "8x8", "--n", str(n), "--blocks", blocks, "--layers", "1,2",
                                         "--arch", "hw", "--role", "--no-check", *extra)
E = [  # name, list of commands ({o} = this entry's output dir), what the search decides
    ("chol_8x8_64",   [AUTO("chol", 64, "4,8") + ["--out", "{o}"]],  "b, placement, layering; carrier by memory feasibility"),
    ("chol_8x8_128",  [AUTO("chol", 128, "4,8,16") + ["--out", "{o}"]], "same"),
    ("chol_8x8_256",  [AUTO("chol", 256, "8,16") + ["--out", "{o}"]], "same (unrolled infeasible -> role)"),
    ("lu_8x8_128",    [AUTO("lu", 128, "4,8,16") + ["--out", "{o}"]], "same"),
    ("trsm_8x8_128",  [AUTO("trsm", 128, "4,8,16") + ["--out", "{o}"]], "same"),
    ("gemm_8x8_64",   [AUTO("gemm", 64, "4,8") + ["--out", "{o}"]],   "same"),
    ("gemm_8x8_128",  [AUTO("gemm", 128, "4,8,16") + ["--out", "{o}"]], "same; role GEMM with two-axis stagger"),
    ("gemv_8x8_64_f16", [W("search", "gemv", "--grid", "8x8", "--n", "64"), W("gen", "gemv", "--grid", "8x8", "--n", "64", "--tree", "searched", "--dtype", "f16", "--arch", "hw", "--out", "{o}")],
                       "reduction-tree search"),
    ("spmv_8x8_512_plaw12", [[PY, f"{ROOT}/spmv_extract.py", "--grid", "8x8", "--n", "512", "--pattern", "plaw:12", "--save", "{o}.extract.json"],
                             W("gen", "spmv", "--grid", "8x8", "--n", "512", "--pattern", "plaw:12", "--design", "{o}.extract.json:extracted:nnzsnake",
                               "--arch", "hw", "--out", "{o}")], "extractor over the identity closure"),
    ("spmv_8x8_512_d05", [[PY, f"{ROOT}/spmv_extract.py", "--grid", "8x8", "--n", "512", "--pattern", "elem:0.05", "--save", "{o}.extract.json"],
                          W("gen", "spmv", "--grid", "8x8", "--n", "512", "--pattern", "elem:0.05", "--design", "{o}.extract.json:extracted:nnzsnake",
                            "--arch", "hw", "--out", "{o}")], "same"),
    ("spmm_8x8_512_plaw12", [TS("--what", "spmm", "--grid", "8x8", "--n", "512", "--pattern", "plaw:12", "--N", "8", "--arch", "hw", "--out", "{o}")], "statement front end"),
    ("sddmm_8x8_512_plaw12", [TS("--what", "sddmm", "--grid", "8x8", "--n", "512", "--pattern", "plaw:12", "--arch", "hw", "--out", "{o}")], "statement front end"),
    ("spgemm_8x8_512_plaw12", [TS("--what", "spgemm", "--grid", "8x8", "--n", "512", "--pattern", "plaw:12", "--arch", "hw", "--out", "{o}")], "statement front end"),
    ("stencil_col_8x8_Z64_T10", [W("gen", "stencil", "--grid", "8x8", "--mapping", "column", "--Z", "64", "--T", "10", "--tiles", "--arch", "hw", "--out", "{o}")], "column mapping"),
    ("heateq9pt_4x6_t2_T30", [SE("--app", "heateq9pt", "--grid", "4x6", "--tile", "2x2", "--T", "30", "--kernel-form", "auto", "--arch", "hw", "--out", "{o}")], "tile-kernel form under the DSR budget"),
    ("grayscott_2x2_t4_T10", [SE("--app", "grayscott", "--grid", "2x2", "--tile", "4x4", "--T", "10", "--kernel-form", "auto", "--arch", "hw", "--out", "{o}")], "same"),
    ("swe_8x8_t1_T50", [SE("--app", "swe", "--grid", "8x8", "--tile", "1x1", "--T", "50", "--kernel-form", "auto", "--arch", "hw", "--out", "{o}")], "same"),
]
# the Tungsten comparison is simulator against simulator: the same three packages for the SDK simulator
E += [(n + "_sim", [[x if x != "hw" else "sim" for x in c] for c in cmds], w) for n, cmds, w in E if n.split("_")[0] in ("heateq9pt", "grayscott", "swe")]

def run(name, cmds, why):
    o = os.path.join(OUT, name); os.makedirs(OUT, exist_ok=True); t = time.time(); log = []
    for c in cmds:
        c = [x.replace("{o}", o) for x in c]; log.append(" ".join(shlex.quote(x) for x in c))
        r = subprocess.run(c, cwd=ROOT, capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip().splitlines()[-6:]
        if r.returncode: print(f"FAIL {name}\n  " + "\n  ".join(tail)); return False
    with open(os.path.join(o, "GEN_CMD.txt"), "w") as f: f.write("# " + why + "\n" + "\n".join(log) + "\n")
    pk = [d for d in (o, f"{o}/unrolled", f"{o}/role") if os.path.exists(f"{d}/layout.csl")]
    ck = subprocess.run(W("check", *pk), cwd=ROOT, capture_output=True, text=True); ok = ck.returncode == 0
    sel = ""
    if os.path.exists(f"{o}/auto.json"):
        b = json.load(open(f"{o}/auto.json"))["best"]; sel = f" b={b['b']} place={b['place']} c={b['c']} fits={b.get('fits')} silicon={b.get('silicon')}"
    print(f"{'OK  ' if ok else 'LINT'} {name} ({time.time()-t:.0f}s){sel} -> {', '.join(os.path.relpath(p, HERE) for p in pk)}")
    if not ok: print("  " + "\n  ".join((ck.stdout + ck.stderr).strip().splitlines()[-6:]))
    return ok

if __name__ == "__main__":
    if "--list" in sys.argv: [print(n, "|", w) for n, _, w in E]; sys.exit()
    want = set(sys.argv[1:])
    res = [run(n, c, w) for n, c, w in E if not want or n in want]
    sys.exit(0 if all(res) else 1)
