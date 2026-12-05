#!/usr/bin/env python3
"""batch14 (2026-12-03): Gray-Scott and SWE without field bundles.  The batch10/11 report: every Gray-Scott / SWE
package failed the SDK 2.10 compiler (hw and the 2.10 simulator) with "exceeded register limit for file 'SS' with limit
16": a bundle view moves the halos of several fields as one mem4d DSD, which the 2.10 backend charges several stride
registers, and two or three of them were live at once (the SDK 1.4 simulator dialect does not check).  With
WL_BUNDLE_FIELDS=0 every halo view is one row or one column of one field, a mem1d DSD, so no view is mem4d.  Cost: more
transfers per round (and SWE falls back to shared colours).  Same configurations as batch11; both dialects.
  python3 regen.py [NAME ...]     python3 regen.py --list
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "batch10"))
import regen as R10
R10.OUT = os.path.join(HERE, "hw"); SE = R10.SE
CFG = [("grayscott", "2x2", "4x4", 10), ("grayscott", "2x2", "4x4", 20), ("grayscott", "4x4", "4x4", 10), ("grayscott", "4x4", "8x8", 10),
       ("swe", "8x8", "1x1", 50), ("swe", "8x8", "1x1", 100), ("swe", "2x2", "4x4", 50), ("swe", "8x8", "4x4", 50)]
E = []
for app, g, t, T in CFG:
    for arch in ("hw", "sim"):
        name = f"{app}_{g}_t{t.split('x')[0]}_T{T}_nobundle" + ("_sim" if arch == "sim" else "")
        E.append((name, [["env", "WL_BUNDLE_FIELDS=0"] + SE("--app", app, "--grid", g, "--tile", t, "--T", str(T), "--kernel-form", "auto", "--arch", arch, "--out", "{o}")],
                  "no field bundles (SS<=16 on the SDK 2.10 compiler)"))
R10.E = E
if __name__ == "__main__":
    if "--list" in sys.argv: [print(n) for n, _, _ in E]; sys.exit()
    want = set(sys.argv[1:]); res = [R10.run(n, c, w) for n, c, w in E if not want or n in want]
    sys.exit(0 if all(res) else 1)
