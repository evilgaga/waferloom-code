"""batch7: the twelve equation-stencil packages of batch6 A after phase fusion (2026-12-02), both dialects.
    python experiments/batch7/regen.py
Same commands as sim6 (stencil_eq.py), same names; what changed is the compiler (README_experiments section 45)."""
import os, sys, subprocess, shutil
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "experiments", "sim6"))
PKGS = [(n, k, a) for n, k, a in __import__("regen").PKGS if k == "st" and not n.startswith("dsr_probe")]
lists = {"hw": [], "sim": []}
for arch in ("hw", "sim"):
    for name, kind, args in PKGS:
        out = os.path.join(HERE, arch, name); shutil.rmtree(out, ignore_errors=True)
        cmd = [sys.executable, "stencil_eq.py"] + args.split() + ["--arch", arch, "--out", out]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True); ok = r.returncode == 0
        last = [l for l in (r.stdout + r.stderr).splitlines() if "executor vs expected" in l or "NOTE" in l]
        print(("OK   " if ok else "FAIL ") + f"{arch}/{name}: " + " | ".join(l.strip()[:90] for l in last[-2:]))
        if ok: lists[arch].append(name); open(os.path.join(out, "GEN_CMD"), "w").write(" ".join(cmd[1:]).replace(ROOT + "/", "") + "\n")
for arch in ("hw", "sim"): open(os.path.join(HERE, f"packages_{arch}.txt"), "w").write("\n".join(lists[arch]) + "\n")
