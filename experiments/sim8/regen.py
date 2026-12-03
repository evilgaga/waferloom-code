"""sim8: the carrier-form A/B set (2026-12-02), both dialects.
  K  the 12 batch7 stencil configurations with the SCALAR tile-kernel form (tilegen.KERNEL_FORM; batch7 = vector form):
     per package, sim8 - batch7 is the kernel form alone, the calibration of O_TERM / O_DSD for KERNEL_FORM="auto"
  G  the five GEMV tree packages of sim6 E/C on the blocking fused-receive carrier (emit_interp.SYNC_FUSED):
     against sim6's 380 / 473 / 583 / 1,508 / 1,719 (1.4.0 simulator) the difference is the carrier form
  C  chol_generic_cyclic_8x8_64_tiles_taskproto on the blocking-receive carrier: against CS-3 68,444 and sim-2.10 66,608
"""
import os, sys, subprocess, shutil, json
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "experiments", "sim6")); import regen as R6
PKGS = [(n + "_scalar", "st", a + " --kernel-form scalar") for n, k, a in R6.PKGS if k == "st" and not n.startswith("dsr_probe")]
PKGS += [(n + "_syncfused", k, a) for n, k, a in R6.PKGS if n.startswith("gemv_")]
PKGS += [("chol_generic_cyclic_8x8_64_tiles_taskproto_sync", "wc", "dag --alg chol --grid 8x8 --n 64 --b 8 --place cyclic --tiles --task-protocol")]
lists = {"hw": [], "sim": []}
for arch in ("hw", "sim"):
    for name, kind, args in PKGS:
        out = os.path.join(HERE, arch, name); shutil.rmtree(out, ignore_errors=True)
        if kind == "gemvjson":
            ok, last = R6.gen(name.replace("_syncfused", ""), kind, args, arch, out)
        else:
            cmd = [sys.executable, "stencil_eq.py" if kind == "st" else "wc.py"] + (["gen"] if kind == "wc" else []) + args.split() + ["--arch", arch, "--out", out]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True); ok = r.returncode == 0
            last = " | ".join(l.strip()[:80] for l in (r.stdout + r.stderr).splitlines() if "executor vs expected" in l or "numpy vs" in l or "Error" in l)
        print(("OK   " if ok else "FAIL ") + f"{arch}/{name}: {last}")
        if ok: lists[arch].append(name); open(os.path.join(out, "GEN_CMD"), "w").write(f"{kind} {args} --arch {arch}\n")
for arch in ("hw", "sim"): open(os.path.join(HERE, f"packages_{arch}.txt"), "w").write("\n".join(lists[arch]) + "\n")
