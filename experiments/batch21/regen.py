#!/usr/bin/env python3
"""batch21 (2026-12-05): the applications of Table 4 under the current lowering, and the tile-size trend.
batch18 showed (SDK 2.10 simulator) that the buffered sends + merged segments ("new") cut the step of SWE 8x8 t1 from
1,515 to 601 cycles and heat 4x6 t2 from 720 to 551; heat t2 then spends ~392 of its 551 cycles in the scalar tile
kernel, most of it loop control and run-time index arithmetic.  tilegen.UNROLL_SCALAR (2026-12-05) emits a small scalar
nest as straight-line code with constant offsets.  Variants:
  cur       current default lowering: new + UNROLL_SCALAR
  nounroll  cur with WL_UNROLL_SCALAR=0 (only where the unrolled form applies: isolates its gain)
Every configuration at T and 2T (the difference is the steady-state step).  Simulator dialect only (apps are compared
simulator against simulator).
  python3 regen.py [NAME ...]     python3 regen.py --list
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "batch10"))
import regen as R10
R10.OUT = os.path.join(HERE, "sim"); SE = R10.SE
# A: the nine application rows of Table 4;  C: tile-size trend (8x8 PE heat, 4x4 PE Gray-Scott)
CFG = [("A", "heateq9pt", "4x6", "2x2", (30, 60)), ("A", "heateq9pt", "8x8", "4x4", (30, 60)), ("A", "heateq9pt", "8x8", "8x8", (30, 60)),
       ("A", "grayscott", "2x2", "4x4", (10, 20)), ("A", "grayscott", "4x4", "4x4", (10, 20)), ("A", "grayscott", "4x4", "8x8", (10, 20)),
       ("A", "swe", "8x8", "1x1", (50, 100)), ("A", "swe", "2x2", "4x4", (50, 100)), ("A", "swe", "8x8", "4x4", (50, 100)),
       ("C", "heateq9pt", "8x8", "16x16", (30, 60)), ("C", "heateq9pt", "8x8", "32x32", (30, 60)), ("C", "grayscott", "4x4", "16x16", (10, 20))]
VAR = {"cur": [], "nounroll": ["WL_UNROLL_SCALAR=0"]}
NOUNROLL = {("heateq9pt", "4x6", "2x2"), ("swe", "8x8", "1x1"), ("grayscott", "2x2", "4x4"), ("grayscott", "4x4", "4x4")}   # where the unrolled form changes the code
E = []
for part, app, g, t, Ts in CFG:
    for T in Ts:
        for v, env in VAR.items():
            if v == "nounroll" and (app, g, t) not in NOUNROLL: continue
            name = f"{app}_{g}_t{t.split('x')[0]}_T{T}_{v}"
            E.append((name, [["env", "WL_BUNDLE_FIELDS=0", *env] + SE("--app", app, "--grid", g, "--tile", t, "--T", str(T), "--kernel-form", "auto", "--arch", "sim", "--out", "{o}")],
                      f"batch21 part {part} variant {v}"))
R10.E = E
if __name__ == "__main__":
    if "--list" in sys.argv: [print(n) for n, _, _ in E]; sys.exit()
    want = set(sys.argv[1:]); res = [R10.run(n, c, w) for n, c, w in E if not want or any(n.startswith(x) for x in want)]
    sys.exit(0 if all(res) else 1)
