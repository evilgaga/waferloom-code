#!/usr/bin/env python3
"""batch17 (2026-12-04): heat on the SDK 2.10 simulator (batch14 covered Gray-Scott and SWE; heat had only batch12's
4x6 T60).  Same generator and flags as batch14 (single field: bundling does not apply).  Output batch17/apps/<name>/.
  python3 regen_apps.py [NAME ...]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "batch10"))
import regen as R10
R10.OUT = os.path.join(HERE, "apps"); SE = R10.SE
CFG = [("heateq9pt", "4x6", "2x2", 30), ("heateq9pt", "4x6", "2x2", 60), ("heateq9pt", "8x8", "4x4", 30), ("heateq9pt", "8x8", "8x8", 30)]
E = []
for app, g, t, T in CFG:
    for arch in ("hw", "sim"):
        name = f"{app}_{g}_t{t.split('x')[0]}_T{T}" + ("_sim" if arch == "sim" else "")
        E.append((name, [["env", "WL_BUNDLE_FIELDS=0"] + SE("--app", app, "--grid", g, "--tile", t, "--T", str(T), "--kernel-form", "auto", "--arch", arch, "--out", "{o}")],
                  "batch17: heat on the SDK 2.10 simulator"))
R10.E = E
if __name__ == "__main__":
    if "--list" in sys.argv: [print(n) for n, _, _ in E]; sys.exit()
    want = set(sys.argv[1:]); res = [R10.run(n, c, w) for n, c, w in E if not want or n in want]
    sys.exit(0 if all(res) else 1)
