"""Single-PE bisection packages for the tilegen code-generation bug seen in batch 1 (CS-3, 2026-11-25: the tile
kernels computed wrong results, bit-identical on the SDK simulator).  Each package runs on ONE PE with no
communication: the tile kernels alone, on known data, compared by run.py.  Tiny, compile in seconds -- run the
whole list on the simulator first (packages_sim.txt), it reproduces the bug.
    python experiments/tilegen_check/regen.py
Variants of the same kernels:
    materialised  (default now)  every DSD operand in its own local var before the builtin call -- the form of the
                                 hand-written kernels that run correctly on CS-3
    inline                       operands derived inline inside the call  -- the batch-1 form (expected to FAIL)
    dsdswitch                    materialised + runtime switch over fixed-length DSDs (no @set_dsd_length)
Kernels: chol n=8 (chol only), chol n=16 (chol, trsmrt, gemm, syrk), lu n=16 (lu, trsm_lu, trsm_ru)."""
import os, sys, subprocess
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WC = [sys.executable, os.path.join(ROOT, "wc.py"), "gen"]
lists = {"hw": [], "sim": []}
for arch in ("hw", "sim"):
    for alg, n in (("chol", 8), ("chol", 16), ("lu", 16)):
        for variant, flags in (("materialised", []), ("inline", ["--inline-dsd"]), ("dsdswitch", ["--dsd-switch"])):
            out = f"experiments/tilegen_check/{arch}/{alg}_1x1_n{n}_{variant}"
            r = subprocess.run(WC + ["dag", "--alg", alg, "--grid", "1x1", "--n", str(n), "--b", "8", "--arch", arch, "--tiles", "--out", os.path.join(ROOT, out)] + flags, capture_output=True, text=True)
            ok = r.returncode == 0; print(("OK   " if ok else "FAIL ") + out)
            if ok: lists[arch].append(out)
for arch, L in lists.items():
    open(os.path.join(ROOT, f"experiments/tilegen_check/packages{'_sim' if arch == 'sim' else ''}.txt"), "w").write("# single-PE tilegen bisection (2026-11-25); run with experiments/batch1/run_batch.sh\n" + "\n".join(L) + "\n")
