#!/usr/bin/env python3
"""batch22 (2026-12-05): the applications of Table 4 on 100x100 PEs, matching Tungsten's 100x100 baselines.
Current default lowering (buffered sends + merge_trivial + UNROLL_SCALAR), simulator dialect, every configuration at
T and 2T.  The 100x100 packages are generated on the server: the instruction-level numpy check of one package takes
more than three minutes on the local machine.
Part P (probe, run first): heat t2 -- does the step stay near batch21's 496 cycles on 100x100 PEs?
Part A: the other six rows (heat t4/t8, Gray-Scott t4/t8, SWE t1/t4).
  python3 regen.py [NAME ...]     python3 regen.py --list
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "batch10"))
import regen as R10
R10.OUT = os.path.join(HERE, "sim"); SE = R10.SE
CFG = [("P", "heateq9pt", "2x2", (30, 60)),
       ("A", "heateq9pt", "4x4", (30, 60)), ("A", "heateq9pt", "8x8", (30, 60)),
       ("A", "grayscott", "4x4", (10, 20)), ("A", "grayscott", "8x8", (10, 20)),
       ("A", "swe", "1x1", (50, 100)), ("A", "swe", "4x4", (50, 100))]
E = []
for part, app, t, Ts in CFG:
    for T in Ts:
        name = f"{app}_100x100_t{t.split('x')[0]}_T{T}"
        E.append((name, [["env", "WL_BUNDLE_FIELDS=0"] + SE("--app", app, "--grid", "100x100", "--tile", t, "--T", str(T), "--kernel-form", "auto", "--arch", "sim", "--out", "{o}")],
                  f"batch22 part {part}"))
R10.E = E
if __name__ == "__main__":
    if "--list" in sys.argv: [print(n) for n, _, _ in E]; sys.exit()
    want = set(sys.argv[1:]); res = [R10.run(n, c, w) for n, c, w in E if not want or any(n.startswith(x) for x in want)]
    sys.exit(0 if all(res) else 1)
