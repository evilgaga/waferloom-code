"""
Rectangular GEMM:  C (m x n) += A (m x k) * B (k x n)  with m != k != n, run:   python examples/gemm_rect_example.py
Shows the per-AXIS tile search: the compiler picks bm, bk, bn separately (tiles are rectangles).
"""
import os, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
import numpy as np
import autogen, blockdag as BD

# the problem's axes and which axes each matrix runs along
sizes = {"m": 32, "k": 64, "n": 96}
axes = {"A": ("m", "k"), "B": ("k", "n"), "C": ("m", "n")}

def gemm_equations(counts, tile):
    """counts = {"m": mb, "k": kb, "n": nb} tiles per axis; tile = {"m": bm, "k": bk, "n": bn} tile lengths"""
    mb, kb, nb = counts["m"], counts["k"], counts["n"]; bm, bk, bn = tile["m"], tile["k"], tile["n"]
    g = BD.BlockDAG("gemm")
    g.input(*[("A", i, kk) for i in range(mb) for kk in range(kb)], *[("B", kk, j) for kk in range(kb) for j in range(nb)], *[("C", i, j) for i in range(mb) for j in range(nb)])
    for kk in range(kb):
        for i in range(mb):
            for j in range(nb):
                g.op("gemm_add", [("A", i, kk), ("B", kk, j), ("C", i, j)], [("C", i, j)], 2 * bm * bk * bn)   # C_ij += A_ik B_kj
    return g

def gemm_data(sizes, tile):
    rng = np.random.default_rng(0); m, k, n = sizes["m"], sizes["k"], sizes["n"]
    A = rng.standard_normal((m, k)).astype(np.float32); B = rng.standard_normal((k, n)).astype(np.float32); C0 = rng.standard_normal((m, n)).astype(np.float32)
    return {"A": A, "B": B, "C": C0}, {"C": (C0.astype(np.float64) + A.astype(np.float64) @ B.astype(np.float64)).astype(np.float32)}

if __name__ == "__main__":
    h, w = 8, 8
    best, out, err = autogen.compile(gemm_equations, sizes, axes, h, w, tiles=["gemm_add"], data=gemm_data,
                                     out=os.path.join(ROOT, "experiments", "examples", "gemm_32x64x96"), arch="wse3-hw")
    print(f"\nchosen tiles {best['tile']} ({best['placement']}); instruction-level check max abs err {err:.2e}")
