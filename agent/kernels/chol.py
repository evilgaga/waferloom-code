"""Reference plugin: right-looking blocked Cholesky, A = L L^T (SPD A, lower L).  Written in the form the agent is
expected to produce -- used to validate the harness and as a worked example in the prompts."""
import numpy as np
from blockdag import BlockDAG
from tilegen import Kernel, sqrt

NAME = "chol"

def build_dag(nb, b):
    g = BlockDAG(NAME)
    A = lambda i, j: ("A", i, j); L = lambda i, j: ("L", i, j)
    for i in range(nb):
        for j in range(i + 1): g.input(A(i, j))                       # lower triangle only
    for k in range(nb):
        g.op("potrf", [A(k, k)], [L(k, k)], flops=b ** 3 / 3)
        for i in range(k + 1, nb):
            g.op("trsmrt", [L(k, k), A(i, k)], [L(i, k)], flops=float(b ** 3))       # L_ik = A_ik L_kk^{-T}
        for i in range(k + 1, nb):
            for j in range(k + 1, i + 1):
                g.op("gemmnt", [L(i, k), L(j, k), A(i, j)], [A(i, j)], flops=2.0 * b ** 3)   # A_ij -= L_ik L_jk^T
    return g

def k_potrf(shapes):
    b = shapes[0][0]; K = Kernel(f"potrf_b{b}", {"L": 2, "A": 2}, {"b": b}); L, A = K.A("L"), K.A("A")
    with K.loop("i", 0, "b"):
        with K.loop("j", 0, "b"): K.assign(L("i", "j"), A("i", "j"))
    with K.loop("k", 0, "b"):
        K.assign(L("k", "k"), sqrt(L("k", "k")))
        with K.loop("i", "k+1", "b"): K.assign(L("i", "k"), L("i", "k") / L("k", "k"))
        with K.loop("j", "k+1", "b"):
            with K.loop("i", "j", "b"): K.assign(L("i", "j"), L("i", "j") - L("i", "k") * L("j", "k"))
    with K.loop("i", 0, "b"):
        with K.loop("j", "i+1", "b"): K.assign(L("i", "j"), 0.0)
    return K

def k_trsmrt(shapes):
    """X = B L^{-T}: solve X L^T = B row by row of L (column k of X uses columns < k)"""
    b = shapes[0][0]; K = Kernel(f"trsmrt_b{b}", {"X": 2, "L": 2, "B": 2}, {"b": b}); X, L, B = K.A("X"), K.A("L"), K.A("B")
    with K.loop("i", 0, "b"):
        with K.loop("j", 0, "b"): K.assign(X("i", "j"), B("i", "j"))
    with K.loop("k", 0, "b"):
        with K.loop("i", 0, "b"): K.assign(X("i", "k"), X("i", "k") / L("k", "k"))
        with K.loop("j", "k+1", "b"):
            with K.loop("i", 0, "b"): K.assign(X("i", "j"), X("i", "j") - X("i", "k") * L("j", "k"))
    return K

def k_gemmnt(shapes):
    b = shapes[0][0]; K = Kernel(f"gemmnt_b{b}", {"C": 2, "A": 2, "B": 2}, {"b": b}); C, A, B = K.A("C"), K.A("A"), K.A("B")
    with K.loop("i", 0, "b"):
        with K.loop("k", 0, "b"):
            with K.loop("j", 0, "b"): K.assign(C("i", "j"), C("i", "j") - A("i", "k") * B("j", "k"))
    return K

KERNELS = {"potrf": k_potrf, "trsmrt": k_trsmrt, "gemmnt": k_gemmnt}

def _t_potrf(b):
    rng = np.random.default_rng(1); G = rng.standard_normal((b, b)); A = (G @ G.T + b * np.eye(b)).astype(np.float32)
    return {"L": np.zeros((b, b), np.float32), "A": A}, {"L": np.linalg.cholesky(A.astype(np.float64))}
def _t_trsmrt(b):
    rng = np.random.default_rng(2); L = (np.tril(rng.standard_normal((b, b))) + b * np.eye(b)).astype(np.float32); B = rng.standard_normal((b, b)).astype(np.float32)
    return {"X": np.zeros((b, b), np.float32), "L": L, "B": B}, {"X": np.linalg.solve(L.astype(np.float64), B.T.astype(np.float64)).T}
def _t_gemmnt(b):
    rng = np.random.default_rng(3); A, B, C = (rng.standard_normal((b, b)).astype(np.float32) for _ in range(3))
    return {"C": C.copy(), "A": A, "B": B}, {"C": C - A @ B.T}
KERNEL_TESTS = {"potrf": _t_potrf, "trsmrt": _t_trsmrt, "gemmnt": _t_gemmnt}

def reference(n, b):
    rng = np.random.default_rng(0)
    G = rng.standard_normal((n, n)).astype(np.float32); A = (G @ G.T + n * np.eye(n)).astype(np.float32)
    ref = np.linalg.cholesky(A.astype(np.float64)).astype(np.float32)
    blk = lambda M: (lambda i, j: M[i*b:(i+1)*b, j*b:(j+1)*b])
    want = lambda x: blk(ref)(x[1], x[2]) if x[0] == "L" else None
    return {"A": blk(A)}, want
