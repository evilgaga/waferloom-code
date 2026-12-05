"""batch9 (2026-12-03): Cholesky with b=4 blocks (the existing uniform-granularity search, never run on Cholesky: every
measured Cholesky package was generated with b=8 by hand).  Shorter panel chain against more, smaller tiles.

Every package exists twice from the same toolchain: <name> = GEMM_FORM "outer" (default) and <name>_row = the 1-D row
form (WL_GEMM_FORM=row), so the simulator (cs_sdk-2.10, the appliance's compiler) gives a clean A/B.  The configurations
are the batch2/batch3 packages that have CS-3 counts, so each A/B also lines up with silicon.
    python experiments/batch9/regen.py [name ...]      (no name: all; every package runs the instruction-level executor)
"""
import os, sys, subprocess
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WC = [sys.executable, os.path.join(ROOT, "wc.py"), "gen"]
B = "experiments/batch9/hw"
PKGS = [  # name, wc.py gen args, CS-3 count of the b=8 package (row form, batch8 round 1)
    ("chol_generic_cyclic_8x8_64_b4_tiles_taskproto", ["dag", "--alg", "chol", "--grid", "8x8", "--n", "64", "--b", "4", "--tiles", "--task-protocol"], 66369),
    # n=128 b=4 does not fit a PE as an unrolled program (resource_estimate 69.5 KB > 44 KB): role carrier, with the b=8
    # role package as the same-round baseline (batch2b: 230,814)
    ("role_chol_8x8_128_b4", ["role", "--alg", "chol", "--grid", "8x8", "--n", "128", "--b", "4"], None),
    ("role_chol_8x8_128_b8", ["role", "--alg", "chol", "--grid", "8x8", "--n", "128", "--b", "8"], 230814),
]

def gen(name, args, form):
    out = f"{B}/{name}" + ("_row" if form == "row" else "")
    cmd = WC + args + ["--arch", "hw", "--out", os.path.join(ROOT, out)]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "WL_GEMM_FORM": form})
    keep = [l for l in r.stdout.splitlines() if any(k in l for k in ("max abs err", "vs expected", "LINT"))][-3:]
    print(("OK   " if r.returncode == 0 else "FAIL ") + out + ("\n       " + "\n       ".join(keep or [r.stderr.strip()[-300:]]))); sys.stdout.flush()
    return out if r.returncode == 0 else None

if __name__ == "__main__":
    want = set(sys.argv[1:])
    for name, args, sil in PKGS:
        if want and name not in want: continue
        for form in ("outer", "row"): gen(name, args, form)
    L = ["# batch9 (hw dialect, run on cs_sdk-2.10 simulator or CS-3): <name> = outer-product GEMM tiles, <name>_row = row form"]
    for name, args, sil in PKGS:
        for sfx in ("", "_row"):
            if os.path.isdir(os.path.join(ROOT, B, name + sfx)): L.append(name + sfx)
    open(os.path.join(ROOT, "experiments/batch9/packages_hw.txt"), "w").write("\n".join(L) + "\n")
