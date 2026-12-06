#!/usr/bin/env python3
"""batch23 (2026-12-05): two design changes of the tile-kernel generator, against batch21 ("cur") on the same
configurations.  Both are choices of the compiler, not edits of an application:
  tilegen.VECTOR_MINMAX  min/max of a vector and a scalar gets a vector shape (@fmaxs; min = neg, max, neg); a nested
                         clamp is split per bound.  Until now it fell back to a scalar loop over the cells.
  stencil_eq.PAIR_SUMS   the identity c f(j-d) + c f(j+d) = c (f(j-d) + f(j+d)): one pair sum per field and offset
                         serves every row offset; the kernel builder prices both forms and keeps the cheaper ("auto").
Variants:  d23 = current default (both on);  nopair = d23 with WL_PAIR_SUMS=off (isolates the identity; the
difference to batch21 cur is then the vector min/max).  Every configuration at T and 2T, simulator dialect.
  python3 regen.py [NAME ...]     python3 regen.py --list
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "batch10"))
import regen as R10
R10.OUT = os.path.join(HERE, "sim"); SE = R10.SE
CFG = [("heateq9pt", "4x6", "2x2", (30, 60)), ("heateq9pt", "8x8", "4x4", (30, 60)), ("heateq9pt", "8x8", "8x8", (30, 60)),
       ("heateq9pt", "8x8", "16x16", (30, 60)), ("heateq9pt", "8x8", "32x32", (30, 60)),
       ("grayscott", "2x2", "4x4", (10, 20)), ("grayscott", "4x4", "4x4", (10, 20)), ("grayscott", "4x4", "8x8", (10, 20)),
       ("swe", "8x8", "1x1", (50, 100)), ("swe", "2x2", "4x4", (50, 100)), ("swe", "8x8", "4x4", (50, 100))]
VAR = {"d23": [], "nopair": ["WL_PAIR_SUMS=off"]}
PAIRED = {("heateq9pt", "8x8"), ("heateq9pt", "16x16"), ("heateq9pt", "32x32"), ("heateq9pt", "4x4"),
          ("grayscott", "4x4"), ("grayscott", "8x8")}          # (app, tile) whose update takes the pair-sum form under "auto"
E = []
for app, g, t, Ts in CFG:
    for T in Ts:
        for v, env in VAR.items():
            if v == "nopair" and (app, t) not in PAIRED: continue
            name = f"{app}_{g}_t{t.split('x')[0]}_T{T}_{v}"
            E.append((name, [["env", "WL_BUNDLE_FIELDS=0", *env] + SE("--app", app, "--grid", g, "--tile", t, "--T", str(T), "--kernel-form", "auto", "--arch", "sim", "--out", "{o}")],
                      f"batch23 variant {v}"))
R10.E = E
if __name__ == "__main__":
    if "--list" in sys.argv: [print(n) for n, _, _ in E]; sys.exit()
    want = set(sys.argv[1:]); res = [R10.run(n, c, w) for n, c, w in E if not want or any(n.startswith(x) for x in want)]
    sys.exit(0 if all(res) else 1)
