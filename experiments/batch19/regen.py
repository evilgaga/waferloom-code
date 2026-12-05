#!/usr/bin/env python3
"""batch19 (2026-12-04): f16 SpMM top-4 regenerated with the fixed generator.  batch16 found that f16 fabric transfers
need buffers at even half-element offsets, which the store allocator did not guarantee after odd-length sparse
metadata (the D2H 'hangs' of batch11/13); compiler/emit_interp.Store + gen_lean now align f16 sparse buffers to two
halves.  Same configurations and selection as batch13 (cost_dag.predict top-4); the batch13 SpMM packages are void.
Output batch19/hw/<name>/top1..4.   python3 regen.py [NAME ...]"""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("b13", os.path.join(HERE, "..", "batch13", "regen.py"))
b13 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b13)
b13.OUT = os.path.join(HERE, "hw")
NAMES = [n for n, _ in b13.E if n.startswith("spmm_")]
if __name__ == "__main__":
    want = set(sys.argv[1:]) or set(NAMES)
    res = [b13.run(n, c) for n, c in b13.E if n in want]
    sys.exit(0 if all(res) else 1)
