#!/usr/bin/env python3
"""batch12 (2026-12-03): experiments added while batch10 / batch11 were running on the server.
  1. GEMV on the fully synchronous carrier (emit_interp.SYNC_FUSED + SYNC_TAIL_SEND): searched trees at 8x8 n=64/128/
     256/512 and 16x16 n=256, and at n=64 the A/B trees (bine = the tree of the measured async package, 392 cycles;
     WaferLLM's two-level tree; MeshGEMV's mirrored two-level tree).
  2. Synchronous vs asynchronous landing receives on a dense kernel (Cholesky cyclic b=8, n=64 / 128; WL_SYNC_RECV=0).
  3. Applications with T doubled (steady state per step = (cycles(2T) - cycles(T)) / T against Tungsten's timer samples).
  python3 regen.py [NAME ...]     python3 regen.py --list
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "batch10"))
import regen as R10
R10.OUT = os.path.join(HERE, "hw"); ROOT = R10.ROOT; W, SE = R10.W, R10.SE
ENV = lambda kv, cmd: ["env", kv] + cmd
def GEMV(grid, n):
    return [W("search", "gemv", "--grid", grid, "--n", str(n)),
            W("gen", "gemv", "--grid", grid, "--n", str(n), "--tree", "searched", "--dtype", "f16", "--arch", "hw", "--out", "{o}")]
def GT(tree): return [W("gen", "gemv", "--grid", "8x8", "--n", "64", "--tree", tree, "--dtype", "f16", "--arch", "hw", "--out", "{o}")]
def CH(n, sync): 
    c = W("gen", "dag", "--alg", "chol", "--grid", "8x8", "--n", str(n), "--b", "8", "--place", "cyclic", "--tiles", "--arch", "hw", "--out", "{o}")
    return [c if sync else ENV("WL_SYNC_RECV=0", c)]
def APP(app, grid, tile, T): return [SE("--app", app, "--grid", grid, "--tile", tile, "--T", str(T), "--kernel-form", "auto", "--arch", "sim", "--out", "{o}")]
E = [(f"gemv_8x8_{n}_f16", GEMV("8x8", n), "sync carrier, reduction-tree search") for n in (64, 128, 256, 512)] + [
    ("gemv_16x16_256_f16", GEMV("16x16", 256), "sync carrier, reduction-tree search"),
    ("gemv_8x8_64_f16_bine", GT("bine"), "A/B carrier: the tree of the async 392-cycle package"),
    ("gemv_8x8_64_f16_twolevel2", GT("twolevel2"), "A/B tree: WaferLLM's two-level"),
    ("gemv_8x8_64_f16_double_twolevel2", GT("double_twolevel2"), "A/B tree: MeshGEMV's mirrored two-level"),
    ("chol_8x8_64_b8_syncrecv", CH(64, True), "A/B receives: synchronous (default)"),
    ("chol_8x8_64_b8_asyncrecv", CH(64, False), "A/B receives: asynchronous (WL_SYNC_RECV=0)"),
    ("chol_8x8_128_b8_syncrecv", CH(128, True), "A/B receives: synchronous (default)"),
    ("chol_8x8_128_b8_asyncrecv", CH(128, False), "A/B receives: asynchronous (WL_SYNC_RECV=0)"),
    ("heateq9pt_4x6_t2_T60_sim", APP("heateq9pt", "4x6", "2x2", 60), "T doubled (partner: batch11 heateq9pt_4x6_t2_T30_sim)"),
    ("grayscott_2x2_t4_T20_sim", APP("grayscott", "2x2", "4x4", 20), "T doubled (partner: batch11 grayscott_2x2_t4_T10_sim)"),
    ("swe_8x8_t1_T100_sim", APP("swe", "8x8", "1x1", 100), "T doubled (partner: batch11 swe_8x8_t1_T50_sim)"),
]
R10.E = E
if __name__ == "__main__":
    if "--list" in sys.argv: [print(n, "|", w) for n, _, w in E]; sys.exit()
    want = set(sys.argv[1:]); res = [R10.run(n, c, w) for n, c, w in E if not want or n in want]
    sys.exit(0 if all(res) else 1)
