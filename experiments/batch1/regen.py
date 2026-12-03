"""Regenerate every batch-1 package (hw/ and sim/ dialects) with the current compiler, and write the two package lists.
    python experiments/batch1/regen.py            (takes a few minutes: every package is also run in the numpy executor)

Since 2026-11-24 the carriers overlap computation and communication (per-op WAITM + lookahead posting).  For the
A/B on the machine, the packages marked *_barrier are the same schedules emitted with the old WAIT-all protocol
(wc.py gen ... --barrier)."""
import os, sys, subprocess
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WC = [sys.executable, os.path.join(ROOT, "wc.py"), "gen"]

def gen(args, out, barrier=False):
    cmd = WC + args + ["--out", os.path.join(ROOT, out)] + (["--barrier"] if barrier else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    last = [l for l in r.stdout.splitlines() if l.strip()][-2:] if r.returncode == 0 else [r.stderr.strip().splitlines()[-1]]
    print(("OK   " if r.returncode == 0 else "FAIL ") + out + "\n       " + "\n       ".join(last))
    return r.returncode == 0

lists = {"hw": [], "sim": []}
for arch in ("hw", "sim"):
    L = lists[arch]
    L.append("# batch 1 (regenerated %s): GEMV reduction trees (search ranking) + Cholesky generic/tilegen vs hand-written lean" % arch)
    L.append("# --- GEMV, 8x8, M=N=64: model ranking searched 244 < kary3 288 < binary 307 < twolevel2 341 (f16 lean constants)")
    for dt in ("f16", "f32"):
        for tree in ("searched", "kary3", "binary", "twolevel2"):
            out = f"experiments/gemv_tree/{arch}/col3_gemv_tree_{tree}_8x8_64_{dt}"
            if gen(["gemv", "--grid", "8x8", "--n", "64", "--tree", tree, "--dtype", dt, "--arch", arch], out): L.append(out)
    L.append("# --- SC26 poster families (Pasqualoni/Canini/De Sensi): model bine 292, unbalanced(0.25) 254, twophase(g=4,bine) 297 at n=64 f16")
    for dt in ("f16", "f32"):
        for tree in ("bine", "unbalanced25", "twophase4bine"):
            out = f"experiments/gemv_tree/{arch}/col3_gemv_tree_{tree}_8x8_64_{dt}"
            if gen(["gemv", "--grid", "8x8", "--n", "64", "--tree", tree, "--dtype", dt, "--arch", arch], out): L.append(out)
    L.append("# --- streaming: tree searched WITH the streaming lowering in the model (n=64: 217, a different tree); and the old searched tree landed (no fusion)")
    for dt in ("f16", "f32"):
        out = f"experiments/gemv_tree/{arch}/col3_gemv_tree_searchedstream_8x8_64_{dt}"
        if gen(["gemv", "--grid", "8x8", "--n", "64", "--tree", "searched_stream", "--dtype", dt, "--arch", arch], out): L.append(out)
    out = f"experiments/gemv_tree/{arch}/col3_gemv_tree_searched_8x8_64_f16_nostream"
    if gen(["gemv", "--grid", "8x8", "--n", "64", "--tree", "searched", "--dtype", "f16", "--arch", arch, "--no-stream"], out): L.append(out)
    L.append("# --- calibration_v2 (refit on the batch-1 CS-3 points with a per-wait SEG term): landed optimum = kary3's shape (410 vs 412, already above);")
    L.append("#     streamed optimum ((*0+1+2)+*3+(*4+5+(*6+7))) 296 vs chain 315, kary3 346 -- the first tree searched under the refit model")
    for dt in ("f16", "f32"):
        out = f"experiments/gemv_tree/{arch}/col3_gemv_tree_searchedv2stream_8x8_64_{dt}"
        if gen(["gemv", "--grid", "8x8", "--n", "64", "--tree", "searched_v2_stream", "--dtype", dt, "--arch", arch], out): L.append(out)
    L.append("# --- overlap A/B: the searched tree with the old WAIT-all protocol (no streaming either)")
    out = f"experiments/gemv_tree/{arch}/col3_gemv_tree_searched_8x8_64_f16_barrier"
    if gen(["gemv", "--grid", "8x8", "--n", "64", "--tree", "searched", "--dtype", "f16", "--arch", arch], out, barrier=True): L.append(out)
    L.append("# --- Cholesky, 8x8, f32: official hand-written measured 32,613 (n=64) / 173,449 (n=128) on CS-3")
    for n, place, tiles in ((64, "cyclic", False), (64, "cyclic", True), (64, "blocked", False), (128, "cyclic", True), (128, "blocked", True)):
        out = f"experiments/generic/{arch}/chol_generic_{place}_8x8_{n}_f32" + ("_tiles" if tiles else "")
        if gen(["dag", "--alg", "chol", "--grid", "8x8", "--n", str(n), "--b", "8", "--place", place, "--arch", arch] + (["--tiles"] if tiles else []), out): L.append(out)
    for n in (64, 128):
        out = f"experiments/chol_3col/{arch}/col3_chol_cyclic_8x8_{n}_f32"
        if gen(["chol", "--grid", "8x8", "--n", str(n), "--b", "8", "--layout", "cyclic", "--arch", arch], out): L.append(out)
    L.append("# --- overlap A/B: Cholesky generic cyclic tiles n=64/128 and the hand-written lean n=128 with the old protocol")
    for n in (64, 128):
        out = f"experiments/generic/{arch}/chol_generic_cyclic_8x8_{n}_f32_tiles_barrier"
        if gen(["dag", "--alg", "chol", "--grid", "8x8", "--n", str(n), "--b", "8", "--place", "cyclic", "--arch", arch, "--tiles"], out, barrier=True): L.append(out)
    out = f"experiments/chol_3col/{arch}/col3_chol_cyclic_8x8_128_f32_barrier"
    if gen(["chol", "--grid", "8x8", "--n", "128", "--b", "8", "--layout", "cyclic", "--arch", arch], out, barrier=True): L.append(out)
    L.append("# --- lowering A/B: the same generic Cholesky (cyclic, tilegen kernels) with pass-through multicasts instead of relay chains")
    L.append("#     multicast = per-source flooding colors + queue rebinding; segments = static pass-through route per (step, comm) + queue rebinding")
    for n, mode in ((128, "multicast"), (128, "segments"), (64, "segments")):
        out = f"experiments/generic/{arch}/chol_generic_cyclic_8x8_{n}_f32_tiles_{mode}"
        if gen(["dag", "--alg", "chol", "--grid", "8x8", "--n", str(n), "--b", "8", "--place", "cyclic", "--arch", arch, "--tiles", "--mode", mode], out): L.append(out)
    L.append("# --- tilegen fallback form: runtime switch over fixed-length DSDs instead of @set_dsd_length (compile insurance)")
    out = f"experiments/generic/{arch}/chol_generic_cyclic_8x8_64_f32_tiles_dsdswitch"
    if gen(["dag", "--alg", "chol", "--grid", "8x8", "--n", "64", "--b", "8", "--place", "cyclic", "--arch", arch, "--tiles", "--dsd-switch"], out): L.append(out)
    L.append("# --- fabric operands: the 5-point stencil as a tilegen kernel reading its four halo strips straight from the input queues")
    out = f"experiments/stencil/{arch}/stencil5_8x8_64x64_T10_f32_tiles_streamed"
    if gen(["stencil", "--grid", "8x8", "--field", "64x64", "--T", "10", "--dtype", "f32", "--arch", arch, "--tiles"], out): L.append(out)
    out = f"experiments/stencil/{arch}/stencil5_8x8_64x64_T10_f32"
    if gen(["stencil", "--grid", "8x8", "--field", "64x64", "--T", "10", "--dtype", "f32", "--arch", arch], out): L.append(out)
    # the other generic packages (not in the batch lists, regenerated so the tree is consistent)
    for alg, place, tiles, n in (("gemm", "cyclic", False, 64), ("gemm", "blocked", False, 64), ("gemm", "cyclic", True, 64), ("trsm", "cyclic", False, 64), ("trsm", "blocked", False, 64), ("trsm", "cyclic", True, 64), ("lu", "cyclic", True, 64)):
        out = f"experiments/generic/{arch}/{alg}_generic_{place}_8x8_{n}_f32" + ("_tiles" if tiles else "")
        gen(["dag", "--alg", alg, "--grid", "8x8", "--n", str(n), "--b", "8", "--place", place, "--arch", arch] + (["--tiles"] if tiles else []), out)
    # stencil / transpose
    for diag in (False, True):
        out = f"experiments/stencil/{arch}/stencil{'9' if diag else '5'}_8x8_64x64_T10_f32"
        gen(["stencil", "--grid", "8x8", "--field", "64x64", "--T", "10", "--dtype", "f32", "--arch", arch] + (["--diag"] if diag else []), out)
    gen(["transpose", "--grid", "8x8", "--b", "8", "--dtype", "f32", "--arch", arch], f"experiments/transpose/{arch}/transpose_8x8_b8_f32")

open(os.path.join(ROOT, "experiments/batch1/packages.txt"), "w").write("\n".join(lists["hw"]) + "\n")
open(os.path.join(ROOT, "experiments/batch1/packages_sim.txt"), "w").write("\n".join(lists["sim"]) + "\n")
print("lists written: experiments/batch1/packages.txt (hw), packages_sim.txt (sim)")
