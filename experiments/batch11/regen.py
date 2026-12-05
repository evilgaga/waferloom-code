#!/usr/bin/env python3
"""batch11 (2026-12-03; regenerate with WL_SYNC_TAIL_SEND=0 -- the packages on the server were generated before that switch): the configuration matrix of the final results table ("WaferLoom 最终实验结果表"), several
configurations per workload, every package from a search entry point (as batch10), under the cost model refit on the
batch8/batch9 CS-3 pairs (tilegen O_DSD_2D/RATE_2D/RATE_1D, cost_dag.SILICON TASK=60; experiments/fit_outer.py).
Dense kernels also get the runner-up block size (<name>_b<k>) when the search's pick differs, as the A/B that tests it.

  python3 regen.py [NAME ...]     python3 regen.py --list
SuiteSparse matrices are read from experiments/matrices/<name>.mtx (download on the server: sparse.tamu.edu).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "batch10"))
import regen as R10
R10.OUT = os.path.join(HERE, "hw"); ROOT = R10.ROOT; PY = R10.PY; W, SE, TS = R10.W, R10.SE, R10.TS
MTX = os.path.join(ROOT, "experiments", "matrices")
def AUTO(alg, n, blocks, grid="8x8"):
    return W("auto", "--alg", alg, "--grid", grid, "--n", str(n), "--blocks", blocks, "--layers", "1,2", "--arch", "hw", "--role", "--no-check", "--out", "{o}")
def SPX(grid, n, pattern, N=1, dtype="f32"):
    return [[PY, f"{ROOT}/spmv_extract.py", "--grid", grid, "--n", str(n), "--pattern", pattern, "--N", str(N), "--save", "{o}.extract.json"],
            W("gen", "spmv", "--grid", grid, "--n", str(n), "--pattern", pattern, "--N", str(N), "--dtype", dtype,
              "--design", "{o}.extract.json:extracted:nnzsnake", "--arch", "hw", "--out", "{o}")]
def GEMV(grid, n):
    return [W("search", "gemv", "--grid", grid, "--n", str(n)),
            W("gen", "gemv", "--grid", grid, "--n", str(n), "--tree", "searched", "--dtype", "f16", "--arch", "hw", "--out", "{o}")]
def APP(app, grid, tile, T):
    return [SE("--app", app, "--grid", grid, "--tile", tile, "--T", str(T), "--kernel-form", "auto", "--arch", "sim", "--out", "{o}")]
S = "schedule search (b, placement, layering), carrier by memory feasibility"
E = [
    # ---- Cholesky / LU (8x8; n=256 and LU n=256 are generated on the server: > 3 min)
    ("chol_8x8_64", [AUTO("chol", 64, "4,8")], S), ("chol_8x8_64_b8", [AUTO("chol", 64, "8")], "A/B: runner-up block size"),
    ("chol_8x8_128", [AUTO("chol", 128, "8,16")], S),
    ("chol_8x8_256", [AUTO("chol", 256, "8,16")], S + " (server)"),
    ("lu_8x8_64", [AUTO("lu", 64, "4,8")], S), ("lu_8x8_128", [AUTO("lu", 128, "8,16")], S),
    ("lu_8x8_256", [AUTO("lu", 256, "8,16")], S + " (server)"),
    # ---- GEMV f16
    ("gemv_8x8_256_f16", GEMV("8x8", 256), "reduction-tree search"),
    ("gemv_16x16_256_f16", GEMV("16x16", 256), "reduction-tree search"),
    # ---- SpMV: input matrices (8x8, 512^2) and PE counts (plaw12)
    ("spmv_8x8_512_rmat", SPX("8x8", 512, f"mtx:{ROOT}/experiments/sim7/matrices/rmat_512.mtx"), "extractor"),
    ("spmv_8x8_west0497", SPX("8x8", 497, f"mtx:{MTX}/west0497.mtx"), "extractor (needs the SuiteSparse file)"),
    ("spmv_8x8_dwt_512", SPX("8x8", 512, f"mtx:{MTX}/dwt_512.mtx"), "extractor (needs the SuiteSparse file)"),
    ("spmv_4x4_256_plaw12", SPX("4x4", 256, "plaw:12"), "extractor"),
    ("spmv_16x16_1024_plaw12", SPX("16x16", 1024, "plaw:12"), "extractor"),
    # ---- SpMM f16 (the CereSpMM precision), N = 8 / 32
    ("spmm_8x8_512_d05_N8_f16", SPX("8x8", 512, "elem:0.05", 8, "f16"), "extractor"),
    ("spmm_8x8_512_d05_N32_f16", SPX("8x8", 512, "elem:0.05", 32, "f16"), "extractor"),
    ("spmm_8x8_512_plaw12_N8_f16", SPX("8x8", 512, "plaw:12", 8, "f16"), "extractor"),
    ("spmm_8x8_512_plaw12_N32_f16", SPX("8x8", 512, "plaw:12", 32, "f16"), "extractor"),
    # ---- SDDMM (Shah et al. is the baseline; the second matrix follows its code's parameters once known)
    ("sddmm_8x8_256_plaw12_K64", [TS("--what", "sddmm", "--grid", "8x8", "--n", "256", "--pattern", "plaw:12", "--K", "64", "--arch", "hw", "--out", "{o}")], "statement front end"),
    ("sddmm_8x8_256_d05_K64", [TS("--what", "sddmm", "--grid", "8x8", "--n", "256", "--pattern", "elem:0.05", "--K", "64", "--arch", "hw", "--out", "{o}")], "statement front end"),
    # ---- 3D Jacobi column mapping
] + [(f"stencil_col_8x8_Z{z}_T10", [W("gen", "stencil", "--grid", "8x8", "--mapping", "column", "--Z", str(z), "--T", "10", "--tiles", "--arch", "hw", "--out", "{o}")], "column mapping")
     for z in (32, 64, 128)] + [
    # ---- applications, SDK simulator (Tungsten's numbers are simulator numbers); first row of each = Tungsten's test.rc
    ("heateq9pt_4x6_t2_T30_sim", APP("heateq9pt", "4x6", "2x2", 30), "Tungsten test.rc t1"),
    ("heateq9pt_8x8_t4_T30_sim", APP("heateq9pt", "8x8", "4x4", 30), "larger grid and tile"),
    ("heateq9pt_8x8_t8_T30_sim", APP("heateq9pt", "8x8", "8x8", 30), "larger tile (compute share)"),
    ("grayscott_2x2_t4_T10_sim", APP("grayscott", "2x2", "4x4", 10), "Tungsten test.rc t1"),
    ("grayscott_4x4_t4_T10_sim", APP("grayscott", "4x4", "4x4", 10), "larger grid"),
    ("grayscott_4x4_t8_T10_sim", APP("grayscott", "4x4", "8x8", 10), "larger tile"),
    ("swe_8x8_t1_T50_sim", APP("swe", "8x8", "1x1", 50), "Tungsten test.rc n8"),
    ("swe_2x2_t4_T50_sim", APP("swe", "2x2", "4x4", 50), "Tungsten test.rc n8-nc4"),
    ("swe_8x8_t4_T50_sim", APP("swe", "8x8", "4x4", 50), "Tungsten NX=8 NY=8 NC=4 NSTEP=50"),
]
R10.E = E
if __name__ == "__main__":
    if "--list" in sys.argv: [print(n, "|", w) for n, _, w in E]; sys.exit()
    want = set(sys.argv[1:]); res = [R10.run(n, c, w) for n, c, w in E if not want or n in want]
    sys.exit(0 if all(res) else 1)
