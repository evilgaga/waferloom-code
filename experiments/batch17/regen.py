#!/usr/bin/env python3
"""batch17 (2026-12-04): our missing 8x8 configurations, generated exactly as batch13 (top-4 under cost_dag.predict),
output in batch17/ours/<name>/.   python3 regen.py chol_8x8_256 lu_8x8_256 spmv_16x16_1024_plaw12"""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("b13", os.path.join(HERE, "..", "batch13", "regen.py"))
b13 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b13)
b13.OUT = os.path.join(HERE, "ours")
if __name__ == "__main__":
    want = set(sys.argv[1:]) or {"chol_8x8_256", "lu_8x8_256", "spmv_16x16_1024_plaw12"}
    res = [b13.run(n, c) for n, c in b13.E if n in want]
    sys.exit(0 if all(res) else 1)
