import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""
Closed forms derived from the dataflow schedules (not fitted: every term is a sum over the
nb = n/b stages of what the busiest PE does in each sub-step).

TRSM (L X = B), h x w block-cyclic, nb = n/b, rb = r/b:
  solve   : only PE row (i mod h) works; each of its PEs solves rb/w blocks of b^3 flops
            -> gamma * sum_i b^3 rb/w                       = gamma * n b^2 r / w
  update  : busiest PE at stage i holds ceil((nb-1-i)/h) row-blocks x rb/w column-blocks
            -> gamma * 2 b^3 (rb/w) sum_i ceil((nb-1-i)/h)  ~ gamma * (n^2 r / p  +  n r b / w)
  comm    : L_ii row multicast (b^2 words, w-1 hops), X_{i,c} column multicasts (busiest
            receiver gets rb/w blocks), L_{ji} row multicasts (busiest receiver gets
            (nb-1-i)/h blocks), each sub-step + STAGE
            -> link * (n b + n r / w + n^2 / (2h))  +  (n/b) * (3 STAGE + alpha (h + w))
Cholesky (right-looking), same conventions:
  diag    : gamma * sum_i b^3/3                               = gamma * n b^2 / 3
  panel   : gamma * b^3 sum_i ceil((nb-1-i)/h)                ~ gamma * (n^2 b / (2h) + n b^2 / 2)
  update  : busiest PE holds ~ (nb-1-i)^2/(2p) + (nb-1-i)/(2h) blocks of 2b^3 (lower triangle)
            -> gamma * (n^3 / (3p) + n^2 b / (2h))
  comm    : L_ii column multicast, L_{ji} row multicasts, L_{ki} column multicasts
            -> link * (n b + n^2/(2h) + n^2/(2w))  +  (n/b) * (5 STAGE + alpha (2h + 2w))
Both minimised over b in {8, 16, 32, 64}.  Memory: block-cyclic home blocks + a stage's
received blocks (as the dataflow memory model).
"""
import math
import collectives as C


def trsm_formula(n, r, b, h, w, gamma, link, alpha):
    p = h * w
    nb, rb = n / b, r / b
    S_ceil = sum(math.ceil((nb - 1 - i) / h) for i in range(int(nb)))      # exact triangular sum
    solve = gamma * nb * b ** 3 * (rb / w)
    update = gamma * 2 * b ** 3 * (rb / w) * S_ceil
    comm_words = nb * b * b + nb * (rb / w) * b * b + (b * b) * S_ceil
    comm = link * comm_words + nb * (3 * C.STAGE + alpha * (h + w))
    return solve + update + comm


def chol_formula(n, b, h, w, gamma, link, alpha):
    p = h * w
    nb = n / b
    S1 = sum(math.ceil((nb - 1 - i) / h) for i in range(int(nb)))
    # busiest PE in the trailing update: it owns |J| = ceil((nb-1-i)/h) row-blocks j > i and, for
    # each, the column-blocks k <= j with k = c (mod w): about (j - i)/w + 1 of them; summing over
    # j in J with mean j ~ i + (nb-i)/2 gives |J| * ((nb-1-i)/(2w) + 1) blocks of 2b^3
    # exact for the block-cyclic mapping: the busiest PE owns J*K/2 + J/2 trailing blocks
    # (J = ceil(m/h) row-blocks, K = ceil(m/w) column-blocks, m = nb-1-i); about J/2 of them are
    # diagonal (syrk, b^3) and the rest off-diagonal (gemm, 2b^3)
    update = 0.0
    for i in range(int(nb)):
        m = nb - 1 - i
        J, K = math.ceil(m / h), math.ceil(m / w)
        update += gamma * 2 * b ** 3 * (J * K / 2 + J / 2)
    diag = gamma * nb * b ** 3 / 3
    panel = gamma * b ** 3 * S1
    comm_words = nb * b * b + (b * b) * S1 + (b * b) * sum(math.ceil((nb - 1 - i) / w) for i in range(int(nb)))
    comm = link * comm_words + nb * (5 * C.STAGE + alpha * 2 * (h + w))
    return diag + panel + update + comm


def trsm_best(n, r, h, w, gamma, link, alpha, mem):
    best = (math.inf, None)
    for b in (8, 16, 32, 64):
        if n % b or r % b:
            continue
        nb, rb = n // b, r // b
        home = (math.ceil(nb / h) * math.ceil(nb / w) / 2 + math.ceil(nb / h) * math.ceil(rb / w)) * b * b
        stage_recv = (math.ceil(rb / w) + math.ceil(nb / h) + 1) * b * b
        if home + stage_recv > mem:
            continue
        c = trsm_formula(n, r, b, h, w, gamma, link, alpha)
        if c < best[0]:
            best = (c, b)
    return best


def chol_best(n, h, w, gamma, link, alpha, mem):
    best = (math.inf, None)
    for b in (8, 16, 32, 64):
        if n % b:
            continue
        nb = n // b
        home = (math.ceil(nb / h) * math.ceil(nb / w) / 2) * b * b
        stage_recv = (math.ceil(nb / h) + math.ceil(nb / w) + 1) * b * b
        if home + stage_recv > mem:
            continue
        c = chol_formula(n, b, h, w, gamma, link, alpha)
        if c < best[0]:
            best = (c, b)
    return best


if __name__ == "__main__":
    import dataflow as DF, schedule_v4 as S4
    hw = S4.HW(gamma=1.5)
    DF.LITE = True
    print("derived closed forms vs the dataflow evaluator")
    worst = 0.0
    for (h, w, n) in ((8, 8, 512), (16, 16, 1024), (8, 32, 1024), (32, 32, 2048), (16, 64, 2048)):
        for b in (8, 16, 32):
            if n // b < max(h, w): continue
            S = DF.trsm_2d(h, w, n, n, b); r = S.cost(hw)
            f = trsm_formula(n, n, b, h, w, 1.5, 1.0, 1.0)
            Cc = DF.chol_2d(h, w, n, b); rc = Cc.cost(hw)
            fc = chol_formula(n, b, h, w, 1.5, 1.0, 1.0)
            e1, e2 = f / r["cost"], fc / rc["cost"]
            worst = max(worst, abs(e1 - 1), abs(e2 - 1))
            print(f"  {h:2d}x{w:<2d} n={n} b={b:2d}: TRSM dataflow {r['cost']:9.0f} formula {f:9.0f} ({e1:.3f})   CHOL dataflow {rc['cost']:9.0f} formula {fc:9.0f} ({e2:.3f})")
    print(f"  worst relative error {100*worst:.1f}%")
