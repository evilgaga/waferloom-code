#!/usr/bin/env python3
"""batch18 (2026-12-04): where the per-step cycles of the stencil applications go, and the first fixes.
batch17 (simulator): ours ~733 cycles/step on heat 4x6 t2 against Tungsten's ~251, ~1,575 against ~489 on SWE 8x8 t1;
the gap is a per-step constant (heat t4 -> t8 adds only ~12 cycles per extra cell).  Five variants per configuration,
each at T and 2T (the difference is the steady-state step).  Four variants:
  base      batch17 code (WL_SEND_BUF_WORDS=0: async sends with completion tasks, blocking receives)
  new       the lowering as of 2026-12-04: buffered blocking sends (emit_interp.SEND_BUF_WORDS) and merged segment
            boundaries (emit_df_unrolled.merge_trivial) -- a time step is straight-line code
  nocomp    new, tile calls dropped     (cost-model calibration only: results wrong by construction)
  nocomm    new, transfers dropped      (cost-model calibration only: results wrong by construction)
  python3 regen.py [NAME ...]     python3 regen.py --list
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "batch10"))
import regen as R10
R10.OUT = os.path.join(HERE, "hw"); SE = R10.SE
CFG = [("heateq9pt", "4x6", "2x2", (30, 60)), ("swe", "8x8", "1x1", (50, 100)), ("grayscott", "2x2", "4x4", (10, 20)), ("heateq9pt", "8x8", "8x8", (30, 60))]
VAR = {"base": ["WL_SEND_BUF_WORDS=0"], "new": [], "nocomp": ["WL_SKIP_COMPUTE=1"], "nocomm": ["WL_SKIP_COMM=1"]}
E = []
for app, g, t, Ts in CFG:
    for T in Ts:
        for v, env in VAR.items():
            for arch in ("hw", "sim"):
                name = f"{app}_{g}_t{t.split('x')[0]}_T{T}_{v}" + ("_sim" if arch == "sim" else "")
                E.append((name, [["env", "WL_BUNDLE_FIELDS=0", *env] + SE("--app", app, "--grid", g, "--tile", t, "--T", str(T), "--kernel-form", "auto", "--arch", arch, "--out", "{o}")],
                          f"batch18 variant {v}"))
R10.E = E
if __name__ == "__main__":
    if "--list" in sys.argv: [print(n) for n, _, _ in E]; sys.exit()
    want = set(sys.argv[1:]); res = [R10.run(n, c, w) for n, c, w in E if not want or any(n.startswith(x) for x in want)]
    sys.exit(0 if all(res) else 1)
