#!/usr/bin/env python3
"""batch24 (2026-12-06): heat (periodic boundary) on 100x100 PEs under the fold placement (stencil_eq.PLACE).
The fold puts logical tile i on physical PE 2i and the second half on 2(n-1-i)+1, so the wrap-around halo travels one
or two hops instead of a whole row or column.  Model (cost_dag.predict), heat t2 per step: 640.4 on 8x8, 16x16, 32x32
and 64x64 (identity placement: 640, 661, 821, 1,141).  Replaces the three heat rows of batch22 part A.
Part S: heat t2/t4/t8 on 100x100, simulator dialect, T and 2T (the Table 4 rows; server-side generation).
Part H: heat t2 on 100x100, CS-3 dialect, T and 2T (same platform as the batch22 probe: 906 cycles per step).
Part C: heat t2 on 4x6, CS-3 dialect, identity placement as in batch21 (same-platform small-grid point; generated here).
  python3 regen.py [NAME ...]     python3 regen.py --list
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "batch10"))
import regen as R10
SE = R10.SE
CFG = [("S", "sim", "100x100", "2x2", "fold"), ("S", "sim", "100x100", "4x4", "fold"), ("S", "sim", "100x100", "8x8", "fold"),
       ("H", "hw", "100x100", "2x2", "fold"),
       ("C", "hw", "4x6", "2x2", "plain")]
E = []
for part, arch, g, t, place in CFG:
    for T in (30, 60):
        name = f"heateq9pt_{g}_t{t.split('x')[0]}_T{T}_{place}" + ("_hw" if arch == "hw" else "")
        E.append((name, [["env", "WL_BUNDLE_FIELDS=0"] + SE("--app", "heateq9pt", "--grid", g, "--tile", t, "--T", str(T), "--kernel-form", "auto",
                                                          "--place", place, "--arch", arch, "--out", "{o}")],
                  f"batch24 part {part}", arch))
if __name__ == "__main__":
    if "--list" in sys.argv: [print(n) for n, _, _, _ in E]; sys.exit()
    want = set(sys.argv[1:]); res = []
    for n, c, w, arch in E:
        if want and not any(n.startswith(x) for x in want): continue
        R10.OUT = os.path.join(HERE, arch); res.append(R10.run(n, c, w))
    sys.exit(0 if all(res) else 1)
