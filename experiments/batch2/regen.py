"""batch 2 (2026-11-25): the carrier brought to the hand-written form -- A/B packages for CS-3.

Changes under test (all default now):
  H  tilegen "hoisted" emission: one DSD per operand built at the level where its offset is known, advanced with one
     @increment_dsd_offset per iteration (official csl-examples form)      A/B: --materialised (batch-1 v2 form)
  D  "direct" segment protocol: the completion task dispatches the pending segment itself; a satisfied wait calls
     the next segment directly (bounded chain)                              A/B: --task-protocol (batch-1 v2 form)
  S  segments lowering (pass-through static routes) as the default for gen chol/dag   A/B: --mode relay
Expected on CS-3 (to be measured): single-PE chol n=8 tilegen_check was 3,606 cycles (model 1,542) -> H alone should
close most of that; Cholesky generic n=64 was 70,889 (official 32,613), n=128 segments 206,769 (official 173,449).
    python experiments/batch2/regen.py          (every package is also run in the instruction-level numpy executor)
"""
import os, sys, subprocess
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WC = [sys.executable, os.path.join(ROOT, "wc.py"), "gen"]

def gen(args, out):
    cmd = WC + args + ["--out", os.path.join(ROOT, out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    last = [l for l in r.stdout.splitlines() if l.strip()][-2:] if r.returncode == 0 else [r.stderr.strip().splitlines()[-1]]
    print(("OK   " if r.returncode == 0 else "FAIL ") + out + "\n       " + "\n       ".join(last)); sys.stdout.flush()
    return r.returncode == 0

lists = {"hw": [], "sim": []}
for arch in ("hw", "sim"):
    L = lists[arch]; B = f"experiments/batch2/{arch}"
    L.append(f"# batch 2 ({arch}): hand-written-form carrier.  Suffixes: (none) = H+D+S defaults; _taskproto = D off; _materialised = H off; _relay = S off")
    L.append("# --- single PE, one tile-kernel call (tilegen_check v1 measured chol n=8: 3,606 cycles, model 1,542): H alone")
    for n in (8, 16):
        for suf, extra in (("", []), ("_materialised", ["--materialised"])):
            out = f"{B}/tile1_chol_1x1_n{n}{suf}"
            if gen(["dag", "--alg", "chol", "--grid", "1x1", "--n", str(n), "--b", str(n), "--tiles", "--arch", arch] + extra, out): L.append(out)
    for suf, extra in (("", []), ("_materialised", ["--materialised"])):
        out = f"{B}/tile1_lu_1x1_n16{suf}"
        if gen(["dag", "--alg", "lu", "--grid", "1x1", "--n", "16", "--b", "16", "--arch", arch] + extra, out): L.append(out)
    L.append("# --- 2 PEs, one transfer between two tile kernels (chol n=16 b=8 on 1x2): the segment protocol D alone")
    for suf, extra in (("", []), ("_taskproto", ["--task-protocol"])):
        out = f"{B}/pingpong_chol_1x2_n16{suf}"
        if gen(["dag", "--alg", "chol", "--grid", "1x2", "--n", "16", "--b", "8", "--tiles", "--arch", arch] + extra, out): L.append(out)
    L.append("# --- 1x8 line, gemm n=64 b=8 (row multicasts along the line): lowering S alone (segments vs relay)")
    for suf, extra in (("", []), ("_relay", ["--mode", "relay"])):
        out = f"{B}/line_gemm_1x8_n64{suf}"
        if gen(["dag", "--alg", "gemm", "--grid", "1x8", "--n", "64", "--b", "8", "--tiles", "--arch", arch] + extra, out): L.append(out)
    L.append("# --- Cholesky generic cyclic 8x8 tilegen, n=64 / 128 (batch-1 v2: 70,889 / 206,769; official 32,613 / 173,449)")
    for n in (64, 128):
        for suf, extra in (("", []), ("_taskproto", ["--task-protocol"]), ("_materialised", ["--materialised"]), ("_relay", ["--mode", "relay"])):
            out = f"{B}/chol_generic_cyclic_8x8_{n}_tiles{suf}"
            if gen(["dag", "--alg", "chol", "--grid", "8x8", "--n", str(n), "--b", "8", "--tiles", "--arch", arch] + extra, out): L.append(out)
    L.append("# --- GEMV bine_line f16 n=64 (batch-1 v2: 392; WaferLLM 238.6; min-PE floor 205): protocol D on the fastest tree")
    for suf, extra in (("", []), ("_taskproto", ["--task-protocol"])):
        out = f"{B}/gemv_bine_8x8_64_f16{suf}"
        if gen(["gemv", "--grid", "8x8", "--n", "64", "--tree", "bine", "--dtype", "f16", "--arch", arch] + extra, out): L.append(out)
    L.append("# --- stencil5 tilegen streamed halos 8x8 64^2 T=10 (batch-1 v2: 12,478; hand 11,173)")
    for suf, extra in (("", []), ("_taskproto", ["--task-protocol"]), ("_materialised", ["--materialised"])):
        out = f"{B}/stencil5_8x8_64_T10_tiles{suf}"
        if gen(["stencil", "--grid", "8x8", "--field", "64x64", "--T", "10", "--tiles", "--arch", arch] + extra, out): L.append(out)
    L.append("# --- ROLE PROGRAM (one pe.csl for every PE, per-level descriptors; code O(1) in n).  v2 = prefetch next level's receives before this level's ops; _v1 = WAIT-all only")
    for name, args in (("role_chol_1x2_16", ["role", "--alg", "chol", "--grid", "1x2", "--n", "16", "--b", "8"]),
                       ("role_chol_8x8_64", ["role", "--alg", "chol", "--grid", "8x8", "--n", "64", "--b", "8"]),
                       ("role_chol_8x8_128", ["role", "--alg", "chol", "--grid", "8x8", "--n", "128", "--b", "8"]),
                       ("role_chol_8x8_256", ["role", "--alg", "chol", "--grid", "8x8", "--n", "256", "--b", "8"]),
                       ("role_lu_8x8_128", ["role", "--alg", "lu", "--grid", "8x8", "--n", "128", "--b", "8"]),
                       ("role_gemm_8x8_128", ["role", "--alg", "gemm", "--grid", "8x8", "--n", "128", "--b", "8"])):
        for suf, extra in (("", []), ("_v1", ["--role-v1"])):
            if name == "role_chol_8x8_256" and suf: continue
            out = f"{B}/{name}{suf}"
            if gen(args + ["--arch", arch] + extra, out): L.append(out)
    L.append("# --- 2.5D layering + reduction tree found by layering.py (c=4 interleaved layers, partials shifted 2 columns, binary tree): n=64 model calib2 30,533 vs 2D 34,905; n=128 92,931 vs 108,722 (segments runs out of colours at n=128: relay)")
    for n, mode in ((64, "segments"), (128, "relay")):
        out = f"{B}/chol_25d_c4_mod_s02_binary_8x8_{n}_tiles" + ("_relay" if mode == "relay" else "")
        if gen(["dag", "--alg", "chol", "--grid", "8x8", "--n", str(n), "--b", "8", "--tiles", "--arch", arch, "--layers", "4", "--layer-tree", "binary", "--layer-mode", "mod", "--layer-shift", "0,2", "--mode", mode], out): L.append(out)
    L.append("# --- the same 2.5D design as a ROLE PROGRAM (symbolic layered Cholesky, blockprog.chol_layered_program)")
    for n in (64, 128):
        out = f"{B}/role_chol25d_c4_s02_8x8_{n}"
        if gen(["role", "--alg", "chol", "--grid", "8x8", "--n", str(n), "--b", "8", "--arch", arch, "--layers", "4", "--layer-tree", "binary", "--layer-shift", "0,2"], out): L.append(out)
    open(os.path.join(ROOT, f"experiments/batch2/packages_{arch}.txt"), "w").write("\n".join(L) + "\n")
print("package lists: experiments/batch2/packages_hw.txt, packages_sim.txt")
