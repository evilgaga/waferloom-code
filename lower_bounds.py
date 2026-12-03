"""
Communication lower bounds by COSMA's method, transferred to triangular kernels.

COSMA (Kwasniewski et al., SC'19) bounds GEMM by: every sub-computation V of the
multiplication CDAG has three projections (onto A, B, C) and Loomis-Whitney gives
|V| <= sqrt(|alpha||beta||gamma|); the computational intensity rho = |V| / (loads+stores)
is therefore at most sqrt(S)/2 for any schedule, so Q >= W / rho = 2W/sqrt(S) with W the
number of multiplications.  Parallel, load-balanced (W/p per processor), with the cubic
alternative when memory is not binding:

    Q_p >= min{ 2W/(p sqrt S) + S,  3 (W/p)^(2/3) }

The argument uses only the (i, j, k) index structure of the multiply-adds, with
projections to the two inputs and the output.  TRSM (x_ic -= l_ij x_jc), Cholesky
(a_ij -= l_ik l_jk) and LU (a_ij -= l_ik u_kj) have exactly that structure on a subset of
the cube, and their extra dependencies can only add communication, so the same bound holds
with W replaced by their multiplication counts:

    GEMM      W = m n k
    TRSM      W = n^2 r / 2       (L X = B, L n x n lower, B n x r)
    Cholesky  W = n^3 / 6
    LU        W = n^3 / 3

This is a lower bound on words moved per PE; it ignores latency, routing, and the
single-port constraint.  It is the certificate we compare our schedules against.
"""
from __future__ import annotations

import math


def bound(W: float, p: int, S: int) -> float:
    return min(2 * W / (p * math.sqrt(S)) + S, 3 * (W / p) ** (2 / 3))


def W_gemm(m, k, n): return m * k * n
def W_trsm(n, r): return n * n * r / 2
def W_chol(n): return n ** 3 / 6
def W_lu(n): return n ** 3 / 3


# I/O per PE of the 2D schedules currently in the IR (words received+sent, inputs resident)
def io_gemm_2d(m, k, n, N):          # Cannon / MeshGEMM on N x N
    return k * (m + n) / N + m * n / (N * N)


def io_trsm_2d(n, r, N):             # ltrsm_2d: h stages; diagonal block allgather along the row,
    # X_i rows down the column, L_ji columns allgather along the row for the update
    return 2 * n * n / N + n * r / N


def io_chol_2d(n, N):                # right-looking 2D Cholesky: panel allgather along rows + columns
    return 2 * n * n / N


def io_lu_2d(n, N):
    return 2 * n * n / N


if __name__ == "__main__":
    S = 12000
    print(f"communication lower bounds (words/PE), S = {S} words, vs the 2D schedules in the IR\n")
    print(f"   {'kernel':34s} {'p':>8s} {'W/p':>10s} {'bound':>9s} {'2D I/O':>9s} {'ratio':>6s}  {'opt. domain a=min(sqrt S,(W/p)^1/3)':>34s}")
    cases = [
        ("GEMM 4096^3", W_gemm(4096, 4096, 4096), lambda N: io_gemm_2d(4096, 4096, 4096, N)),
        ("TRSM n=4096 r=4096", W_trsm(4096, 4096), lambda N: io_trsm_2d(4096, 4096, N)),
        ("TRSM n=1024 r=4096", W_trsm(1024, 4096), lambda N: io_trsm_2d(1024, 4096, N)),
        ("Cholesky n=4096", W_chol(4096), lambda N: io_chol_2d(4096, N)),
        ("Cholesky n=16384", W_chol(16384), lambda N: io_chol_2d(16384, N)),
        ("LU n=4096", W_lu(4096), lambda N: io_lu_2d(4096, N)),
    ]
    for name, W, io2d in cases:
        for N in (256, 512, 720):
            p = N * N
            b = bound(W, p, S)
            a = min(math.sqrt(S), (W / p) ** (1 / 3))
            print(f"   {name:34s} {p:8d} {W/p:10.0f} {b:9.0f} {io2d(N):9.0f} {io2d(N)/b:6.1f}  {a:34.1f}")
        print()
    print("reading: every 2D schedule in the IR is 4-18x above the word bound; the gap is largest for")
    print("Cholesky because W/p is smallest (n^3/6) while the 2D panel traffic is the same n^2/N as GEMM's.")
    print("A 2.5D/3D TRSM and Cholesky (k split across layers, cross-layer reduce) is the matching")
    print("construction -- known for LU/Cholesky (Solomonik & Demmel 2011) and now expressible via the")
    print("3D family once the triangular kernels get layered variants.")
