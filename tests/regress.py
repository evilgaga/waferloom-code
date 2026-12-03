"""
tests/regress.py -- the regression suite: every equivalence check of the pipeline in one command (2026-11-26).

    python tests/regress.py            # ~10 min: everything below
    python tests/regress.py --quick    # ~2 min: skips the package regeneration

Stages (each prints PASS/FAIL, the script exits 1 on any FAIL):
  1. csl_tile_exec   emitted tile-kernel CSL text == IR interpreter, every LIBRARY kernel, b in {8,16}, both forms
  2. blockprog       symbolic program: instantiate == hand DAG; expand == blockdag.schedule; PE-local view == expand
  3. layered         symbolic 2.5D Cholesky: parametric schedule verifies, numpy == LAPACK, PE view == expand
  4. parametric      role-program numpy model == unrolled numpy execution (20 configurations)
  5a block-sparse    sparse.prune: pruned DAG == dense schedule on the same block-sparse matrix (chol band, gemm random, lu band)
  5. layering        layer_reduce rewrite: numpy == unlayered schedule for chol/gemm small cases
  6. role packages   check_role on every experiments/batch2/hw/role_* package (python print of pe.csl, async driver)
  7. lint            selfcheck + csl_lint on every batch-2 hw package
  8. gen (not quick) regenerate three representative packages through the instruction-level executor:
                     chol generic 4x4 n=32 segments; chol 2.5D 4x4 n=64 multicast (the set/Counter bug); gemv bine f16;
                     stencil column-per-PE 4x4 Z=16; SpMM on packed-CSR tiles 4x4 n=64 N=4 (sparse.py)
"""
import re, os, sys, subprocess, time, glob, json
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "compiler"))
PY = sys.executable
results = []


def run(name, cmd, must_contain=None, timeout=1800, env=None):
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT, env={**os.environ, **(env or {})})
    ok = r.returncode == 0 and (must_contain is None or must_contain in r.stdout)
    tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
    results.append((name, ok, round(time.time() - t, 1), tail[0][:160]))
    print(f"{'PASS' if ok else 'FAIL'} {name:40s} {time.time() - t:6.1f}s  {tail[0][:120]}"); sys.stdout.flush()
    return ok


def main():
    quick = "--quick" in sys.argv
    run("csl_tile_exec", [PY, "compiler/csl_tile_exec.py"])
    run("blockprog", [PY, "blockprog.py"])
    run("layered chol (symbolic 2.5D)", [PY, "-c", '''
import sys; sys.path.insert(0, "."); sys.path.insert(0, "compiler")
import blockprog as BP, blockdag as BD, numpy as np, make_initial_store as MIS, layering as LY
bad = 0
for c, (h, w), nb in ((2, (4, 4), 8), (4, (4, 4), 8), (4, (8, 8), 16)):
    P = BP.chol_layered_program(c, shift=(0, max(1, w // c))); b = 8; P.fit_levels(nbs=(2 * c, 3 * c, 4 * c))
    place = BP.Placement("cyclic", h, w, nb, layers=P.layers)
    S1 = P.expand(nb, h, w, place.home, b); ok, msg = S1.verify(); BD.tiles_for(S1, ["chol", "trsmrt", "gemm", "syrk"], b)
    mats = LY._mats("chol", nb * b, b, np.random.default_rng(0)); val = MIS.run_numpy(S1, mats)
    A = np.block([[mats["A"](i, j) if j <= i else mats["A"](j, i).T for j in range(nb)] for i in range(nb)]); Lref = np.linalg.cholesky(A.astype(np.float64))
    err = max(float(np.abs(val[("L", i, j)] - Lref[i*b:(i+1)*b, j*b:(j+1)*b]).max()) for i in range(nb) for j in range(i + 1))
    pv = BP.check_pe_view(P, nb, h, w, "cyclic")
    good = ok and err < 1e-3 and pv[0]; bad += not good
    print(f"c={c} {h}x{w} nb={nb}: verify {ok}, numpy vs LAPACK {err:.1e}, pe_view {pv[0]}")
sys.exit(1 if bad else 0)
'''])
    run("parametric (role model == unrolled)", [PY, "compiler/parametric.py"])
    run("block-sparse prune (chol band, gemm random)", [PY, "-c", '''
import sys; sys.path.insert(0, "."); import sparse as SP
bad = 0
for alg, pat in (("chol", "band:2"), ("gemm", "random:0.25"), ("lu", "band:1")):
    rows = SP.search(alg, 64, [8], 4, 4, pat, ("cyclic",))
    pr = [r for r in rows if r["pruned"]][0]; bad += not (pr["err"] is not None and pr["err"] < 1e-3 and pr["dropped"] > 0)
    print(f"{alg} {pat}: dropped {pr['dropped']} ops, pruned vs dense err {pr['err']:.1e}")
sys.exit(1 if bad else 0)
'''])
    run("sparse tile formats (numpy, 3 patterns x 4 formats)", [PY, "-c", '''
import sys; sys.path.insert(0, "."); sys.path.insert(0, "compiler"); import sparse as SP
bad = 0
for spec in ("elem:0.05", "eband:3", "mix:0.02:2"):
    A = SP.sparse_matrix(128, spec)
    for N in (1, 4):
        for r in SP.spmv_search(4, 4, A, N, ("binary",), xps=(1, 2), reorders=("none", "nnzsnake"), splits=("uniform", "nnz")): bad += r["err"] > 1e-3
print(f"formats csr/coo/ell/dia/auto on 3 patterns x N in (1,4): {'all correct' if not bad else str(bad) + ' WRONG'}"); sys.exit(1 if bad else 0)
'''])
    run("stencil equations (heateq9pt / gray-scott / swe)", [PY, "-c", '''
import sys; sys.path.insert(0, "."); sys.path.insert(0, "compiler"); import stencil_eq as SE
bad = 0
for name, (h, w, b, T) in (("heateq9pt", (4, 4, 4, 10)), ("grayscott", (2, 2, 4, 10)), ("swe", (4, 4, 4, 10))):
    app = SE.APPS[name](); err, info, S = SE.check_numpy(app, h, w, b, b, T, SE.initial_fields(app, h, w, b, b)); bad += err > 1e-4
    print(f"{name} {h}x{w} tiles {b}x{b} T={T}: tile kernels vs reference rel err {err:.1e}")
sys.exit(1 if bad else 0)
'''])
    run("spmv identities (egglog: 5 axes = closure subset, 4 beyond, 4 rejected)", [PY, "-c", '''
import subprocess, sys
out = subprocess.run([sys.executable, "spmv_egraph.py", "8x16"], capture_output=True, text=True).stdout
ok = out.count("[ok]") == 14 and out.count("[rejected]") == 4 and "NOT DERIVABLE" not in out and "BUG" not in out
print(("all 14 designs derivable, 4 wrong programs rejected" if ok else "FAIL\\n" + out)); sys.exit(0 if ok else 1)
'''])
    run("spmv extraction (closure DP -> calib2, 4x4 plaw)", [PY, "-c", '''
import spmv_extract as SE, sparse as SP, numpy as np
A = SP.sparse_matrix(128, "plaw:8"); X = np.random.default_rng(1).standard_normal(128).astype(np.float32)
c = SE.candidates(A, 4, 4, 1); res = [SE.calib2_of(A, X, 4, 4, 1, e)[:2] for e in c]
bad = sum(r[1] > 1e-3 for r in res); print(f"{len(c)} candidates, all verify+numpy ok, calib2 best {min(r[0] for r in res)}" if not bad else f"FAIL {bad}"); import sys; sys.exit(1 if bad else 0)
'''])
    run("statement front end == hand-written constructors (11 cases)", [PY, "tensor_stmt.py"], must_contain="reproduces")
    run("kernelgen: generated kernels on packed tiles (6 statements x formats)", [PY, "kernelgen.py"], must_contain="spgemm csr.csr")
    run("format harness: SELL-C submission (load/roundtrip/kernels/csl/package/cost)", [PY, "agent/format_harness.py", "agent/formats/sell.py", "--out", "/tmp/regress_sell"], must_contain="PASS")
    run("ring-switch lowering: chol 8x8 n=64 ring (3 colours) + segments partner, executor", [PY, "compiler/regen_ring.py"], must_contain="chol_8x8_64_seg", env={"QUICK": "1", "OUTROOT": "/tmp/regress_ring"})
    run("layering rewrite", [PY, "layering.py", "--alg", "chol", "--grid", "4x4", "--n", "32", "--layers", "1,2", "--trees", "binary", "--modes", "mod"], must_contain="candidates")
    pk = sorted(glob.glob("experiments/batch2/hw/role_*"))
    if pk: run(f"check_role x{len(pk)}", [PY, "compiler/check_role.py"] + pk)
    # packages that failed to LINK on CS-3 (.bss/.text, batch2 bug #3 family); csl_lint L10 now predicts every one of them
    # (2026-12-01 calibration) and they stay in the tree as the calibration set, so they are expected to fail here
    LINK_FAILED = {"chol_25d_c4_mod_s02_binary_8x8_128_tiles_relay", "chol_25d_mirror_band_c4_s20_chain_8x8_128_tiles",
                   "chol_mirror_band_8x8_128_tiles", "line_gemm_1x8_n64_relay", "stmt_sddmm_8x8_512_plaw12_K64", "stmt_spgemm_8x8_512_plaw12_nnz"}
    # the batch2 stencil-equation packages (heateq / grayscott / swe) failed to compile on CS-3 (SS<=16, bug #8) and are not
    # "lint OK" references either
    allp = [d for d in sorted(glob.glob("experiments/batch2/hw/*")) if os.path.isdir(d) and not os.path.basename(d).startswith(("role_", "heateq", "grayscott", "swe")) and os.path.basename(d) not in LINK_FAILED]
    lf = [d for d in sorted(glob.glob("experiments/batch2/hw/*")) if os.path.basename(d) in LINK_FAILED]
    if lf:
        r = subprocess.run([PY, "compiler/csl_lint.py"] + lf, capture_output=True, text=True, cwd=ROOT)
        caught = sum(1 for l in r.stdout.splitlines() if "problems" in l)
        results.append((f"lint predicts link failures x{len(lf)}", caught == len(lf), 0, f"{caught}/{len(lf)} flagged")); print(f"{'PASS' if caught == len(lf) else 'FAIL'} lint predicts the {len(lf)} CS-3 link failures: {caught} flagged")
    ss = sorted(glob.glob("experiments/batch5/failed_ss16/*"))          # the 12 SS<=16 compile failures of batch5 A/B (2026-12-01)
    if ss:
        r = subprocess.run([PY, "compiler/csl_lint.py"] + ss, capture_output=True, text=True, cwd=ROOT)
        caught = sum(1 for l in r.stdout.splitlines() if "problems" in l and "L9" not in l)
        l9 = sum(1 for d in ss if any("L9" in l for l in r.stdout.splitlines()))
        caught = sum(1 for l in r.stdout.splitlines() if re.match(r"\S+\s+\d+ problems", l))
        results.append((f"lint predicts SS<=16 failures x{len(ss)}", caught == len(ss), 0, f"{caught}/{len(ss)} flagged")); print(f"{'PASS' if caught == len(ss) else 'FAIL'} lint predicts the {len(ss)} CS-3 SS<=16 failures: {caught} flagged")
        linked = [d for d in ("experiments/batch2/hw/role_chol_8x8_256", "experiments/batch2/hw/role_lu_8x8_128_v1", "experiments/batch2/hw/stencil5_8x8_64_T10_tiles", "experiments/batch3/hw/gemm_generic_cyclic_8x8_64_tiles") if os.path.isdir(d)]
        r = subprocess.run([PY, "compiler/csl_lint.py"] + linked, capture_output=True, text=True, cwd=ROOT)
        false_l9 = sum(1 for l in r.stdout.splitlines() if "L9" in l)
        results.append(("lint L9 accepts programs that linked on CS-3", false_l9 == 0, 0, f"{false_l9} false L9")); print(f"{'PASS' if false_l9 == 0 else 'FAIL'} lint L9 accepts {len(linked)} programs that linked on CS-3: {false_l9} false L9")
    if allp:
        r = subprocess.run([PY, "wc.py", "check"] + allp, capture_output=True, text=True, cwd=ROOT)
        bad = [l for l in r.stdout.splitlines() if l.strip() and not re.search(r"OK(-W\d+)?$", l.rstrip()) and not l.startswith("=") and not l.lstrip().startswith("warning:")]
        ok = r.returncode == 0 and not bad
        results.append((f"lint x{len(allp)}", ok, 0, (bad[0] if bad else "all OK")[:160])); print(f"{'PASS' if ok else 'FAIL'} lint x{len(allp)}  {(bad[0] if bad else 'all OK')[:120]}")
    if not quick:
        run("gen chol generic 4x4 n=32 segments", [PY, "wc.py", "gen", "dag", "--alg", "chol", "--grid", "4x4", "--n", "32", "--b", "8", "--tiles", "--arch", "hw", "--out", "/tmp/regress_chol"], must_contain="max abs err")
        run("gen chol 2.5D 4x4 n=64 multicast", [PY, "wc.py", "gen", "dag", "--alg", "chol", "--grid", "4x4", "--n", "64", "--b", "8", "--tiles", "--arch", "hw", "--layers", "2", "--layer-tree", "chain", "--layer-shift", "0,2", "--mode", "multicast", "--out", "/tmp/regress_c2mc"], must_contain="max abs err")
        run("gen gemv double bine f16 8x8 (R13 split tree, two streams per queue per step)", [PY, "wc.py", "gen", "gemv", "--grid", "8x8", "--n", "64", "--tree", "double_bine", "--dtype", "f16", "--arch", "hw", "--out", "/tmp/regress_gemv_dbl"], must_contain="numpy vs x@W")
        run("reduce e-graph R12+R13 (double tree derivable, dropped leaf and repeated segment rejected)", [PY, "reduce_egraph.py"], must_contain="R13 double bine: derivable; split(binary|chain): derivable; segment 0 twice: rejected")
        run("gen gemv bine f16 8x8", [PY, "wc.py", "gen", "gemv", "--grid", "8x8", "--n", "64", "--tree", "bine", "--dtype", "f16", "--arch", "hw", "--out", "/tmp/regress_gemv"], must_contain="numpy vs x@W")
        run("gen sddmm 4x4 n=128 K=16 (generated kernel package)", [PY, "tensor_stmt.py", "gen", "--what", "sddmm", "--grid", "4x4", "--n", "128", "--pattern", "plaw:8", "--K", "16", "--out", "/tmp/regress_sddmm"], must_contain="executor max abs err")
        run("gen spgemm 4x4 n=128 (generated kernel package)", [PY, "tensor_stmt.py", "gen", "--what", "spgemm", "--grid", "4x4", "--n", "128", "--pattern", "plaw:8", "--out", "/tmp/regress_spgemm"], must_contain="executor max abs err")
        run("gen spmm auto-format 4x4 n=64 N=4", [PY, "wc.py", "gen", "spmv", "--grid", "4x4", "--n", "64", "--pattern", "mix:0.05:1", "--N", "4", "--tree", "binary", "--format", "auto", "--arch", "hw", "--out", "/tmp/regress_spmm"], must_contain="max abs err")
        run("gen stencil_eq gray-scott 2x2 package", [PY, "stencil_eq.py", "--app", "grayscott", "--grid", "2x2", "--tile", "4x4", "--T", "4", "--out", "/tmp/regress_gs"], must_contain="executor vs expected")
        run("gen stencil column-per-PE 4x4 Z=16", [PY, "wc.py", "gen", "stencil", "--grid", "4x4", "--mapping", "column", "--Z", "16", "--T", "4", "--arch", "hw", "--out", "/tmp/regress_stcol"], must_contain="numpy executor vs reference")
        run("gen role chol 2.5D 4x4", [PY, "wc.py", "gen", "role", "--alg", "chol", "--grid", "4x4", "--n", "64", "--b", "8", "--arch", "hw", "--layers", "2", "--out", "/tmp/regress_role25"], must_contain="vs expected: 0.0e+00")
    nbad = sum(1 for _, ok, _, _ in results if not ok)
    print(f"\n{len(results) - nbad}/{len(results)} stages passed")
    json.dump([{"stage": n, "ok": ok, "seconds": t, "tail": tl} for n, ok, t, tl in results], open("tests/regress_last.json", "w"), indent=1)
    sys.exit(1 if nbad else 0)


if __name__ == "__main__": main()
