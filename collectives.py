"""
Collective-communication cost models for the WSE, after Luczynski, Gianinazzi et al.,
"Near-Optimal Wafer-Scale Reduce" (HPDC'24).  Spatial model:
    T = max(C, E/N + L) + (2*T_R + 1) * D
C contention (words through one PE's single ramp port), E energy (total hops), N links
used, L distance (max hops), D depth (dependent PE stages), T_R = 2 ramp latency.
Unit: cycles; B = vector length in 32-bit words; P = PEs in a line.

Patterns (1D, along a row or column of P PEs):
    star, chain, tree, two_phase            (Lemmas 5.1-5.4)
    auto_gen  : optimal pre-order reduction tree by DP over (depth, contention)  (Sec 5.5)
    lower_bound : DP lower bound on energy per depth                              (Sec 5.6)
Broadcast is flooding multicast: B + P + 2*T_R (optimal, Lemma 4.1).
Allgather = every PE floods its block, serialized at the receiving ramp port.
2D reduce over an h x w group: X-Y (row reduce then column reduce) or snake (chain over
all h*w PEs, bandwidth-optimal for B >> P).
Colors: 1D patterns use <= 3 routable colors, 2D patterns <= 5 (Sec 8.2).
"""
from __future__ import annotations

import math
from functools import lru_cache

TR = 2.0
STAGE = 2 * TR + 1        # one dependent receive/forward stage


# ----------------------------------------------------------------------------
# 1D reduce patterns
# ----------------------------------------------------------------------------
def star(P: int, B: float) -> float:
    return B * (P - 1) + 2 * TR + 1


def chain(P: int, B: float) -> float:
    return B + (2 * TR + 2) * (P - 1)


def tree(P: int, B: float) -> float:
    lg = max(1.0, math.log2(P))
    return max(B * lg, B * P / (2 * (P - 1)) * lg + P - 1) + STAGE * lg


def two_phase(P: int, B: float) -> float:
    S = max(1.0, math.sqrt(P))
    return max(2 * B, 2 * B - 2 * B / S + P) + (2 * S - 2) * STAGE


@lru_cache(maxsize=None)
def _E_auto(P: int, D: int, C: int) -> float:
    """minimum energy (per vector element) of a pre-order reduction tree on P PEs with
    depth <= D and contention <= C (Sec 5.5 recursion)."""
    if P == 1:
        return 0.0
    if D <= 0 or C <= 0:
        return math.inf
    best = math.inf
    for i in range(1, P):           # root already holds the sum of i PEs; last message from i+1
        e = _E_auto(i, D, C - 1) + _E_auto(P - i, D - 1, C) + i
        if e < best:
            best = e
    return best


def auto_gen_shape(P: int, B: float):
    """(time, depth, contention) of the best pre-order reduction tree, P <= 64."""
    best = (math.inf, None, None)
    for D in range(1, P + 1):
        for C in range(1, P):
            E = _E_auto(P, D, C)
            if E == math.inf:
                continue
            t = max(C * B, B * E / (P - 1) + P - 1) + D * STAGE
            if t < best[0]:
                best = (t, D, C)
    return best


def auto_gen(P: int, B: float, max_depth: int | None = None) -> float:
    """best pre-order reduction tree; O(P^4) -> use for P <= 64, else the best fixed pattern."""
    if P == 1:
        return 0.0
    if P > 64:
        return min(star(P, B), chain(P, B), tree(P, B), two_phase(P, B))
    return auto_gen_shape(P, B)[0]


@lru_cache(maxsize=None)
def _E_star(P: int, D: int) -> float:
    """lower bound on energy per element for reducing P PEs with depth <= D (Lemma 5.5)."""
    if P == 1:
        return 0.0
    if D <= 0:
        return math.inf
    best = math.inf
    for i in range(1, P):
        e = _E_star(i, D) + _E_star(P - i, D - 1) + min(i, P - i + 1)
        if e < best:
            best = e
    return best


def lower_bound(P: int, B: float) -> float:
    """T*(P,B) >= min_D  B*E*(P,1,D)/(P-1) + P-1 + D*(2T_R+1)   (Sec 5.6), P <= 256."""
    if P == 1:
        return 0.0
    best = math.inf
    for D in range(1, P + 1):
        E = _E_star(P, D)
        if E == math.inf:
            continue
        best = min(best, B * E / (P - 1) + P - 1 + D * STAGE)
    return best


def reduce_line(P: int, B: float) -> float:
    """best available 1D reduce."""
    if P == 1:
        return 0.0
    return min(star(P, B), chain(P, B), tree(P, B), two_phase(P, B), auto_gen(P, B) if P <= 32 else math.inf)


# ----------------------------------------------------------------------------
# broadcast / allgather / reduce-scatter
# ----------------------------------------------------------------------------
def broadcast_line(P: int, B: float) -> float:
    return 0.0 if P == 1 else B + P + 2 * TR


def allgather_line(P: int, B: float) -> float:
    """every PE owns B words and ends with all P*B.  Each PE floods its block (multicast);
    the single ramp port receives (P-1)*B words -> contention; energy P*B*(P-1)/2 per
    direction over 2(P-1) bidirectional links; distance P-1."""
    if P == 1:
        return 0.0
    C = (P - 1) * B
    E_over_N = P * B / 2.0
    return max(C, E_over_N + P - 1) + 2 * TR


def reduce_scatter_line(P: int, B_total: float) -> float:
    """P PEs each hold a B_total-word partial; each ends with B_total/P of the sum.
    = P pipelined reduces of B_total/P words to different roots: contention (P-1)*B_total/P
    at the ramp, plus the depth/latency of the chosen pattern on one block.
    A piece is at least one wavelet (chunks smaller than a word are unphysical)."""
    if P == 1:
        return 0.0
    b = max(1.0, B_total / P)
    return max((P - 1) * b, reduce_line(P, b))


# ----------------------------------------------------------------------------
# 2D reduce over an h x w group (all PEs hold a B-word partial; result at one PE)
# ----------------------------------------------------------------------------
def reduce_2d_xy(h: int, w: int, B: float) -> float:
    return reduce_line(w, B) + reduce_line(h, B)


def reduce_2d_snake(h: int, w: int, B: float) -> float:
    return chain(h * w, B)


def reduce_2d(h: int, w: int, B: float) -> float:
    return min(reduce_2d_xy(h, w, B), reduce_2d_snake(h, w, B))


def broadcast_2d(h: int, w: int, B: float) -> float:
    return B + h + w - 2 + 2 * TR + 1


COLORS = {"reduce_1d": 3, "reduce_2d": 5, "broadcast": 1, "allgather": 3,
          "lgemm_mesh": 6, "lgemm_cannon": 4, "lgemm_summa": 4}


# ----------------------------------------------------------------------------
# Free-root (two-way) reduce: the root may sit anywhere in the line and receive from both
# sides in parallel.  MeshGEMV's two-way K-tree is a member; the 1D bound above assumes
# the root at an end, so it does NOT apply to two-way patterns -- this one does.
# ----------------------------------------------------------------------------
def _side_cost_terms(P_side: int, B: float, D: int, C: int):
    """energy/N + distance for one side (P_side PEs including the root?), no: P_side PEs
    reducing INTO the root which is outside them -> treat as reduce on P_side+1 PEs with
    the root at the end."""
    if P_side == 0:
        return 0.0, 0.0, True
    P = P_side + 1
    E = _E_auto(P, D, C)
    if E == math.inf:
        return None, None, False
    return B * E / (P - 1), float(P - 1), True


def auto_gen_free_root(P: int, B: float) -> float:
    """best pre-order tree with the root anywhere; both sides use the same (D, C) budget
    (symmetric restriction keeps it O(P^3)).  P <= 64."""
    if P == 1:
        return 0.0
    if P > 64:
        return math.inf
    best = math.inf
    for r in range(0, P):                      # r PEs on the left of the root, P-1-r on the right
        L, R = r, P - 1 - r
        for D in range(1, P + 1):
            for C in range(1, P):
                eL, dL, okL = _side_cost_terms(L, B, D, C)
                eR, dR, okR = _side_cost_terms(R, B, D, C)
                if not (okL and okR):
                    continue
                cont = (C if L else 0) * B + (C if R else 0) * B
                t = max(cont, max(eL + dL, eR + dR)) + D * STAGE
                best = min(best, t)
    return best


def lower_bound_free_root(P: int, B: float) -> float:
    """two-way version of the Sec 5.6 bound: root anywhere, each non-empty side delivers
    at least one full B-vector (contention >= B per side), energies on disjoint links."""
    if P == 1:
        return 0.0
    best = math.inf
    for r in range(0, P):
        L, R = r, P - 1 - r
        for D in range(1, P + 1):
            terms = []
            cont = 0.0
            ok = True
            for side in (L, R):
                if side == 0:
                    continue
                E = _E_star(side + 1, D)
                if E == math.inf:
                    ok = False; break
                terms.append(B * E / side + side)
                cont += B
            if not ok:
                continue
            best = min(best, max(cont, max(terms)) + D * STAGE)
    return best


# ----------------------------------------------------------------------------
# Grid transpose [MC,MR] -> [MR,MC] on an N x N mesh with XY (dimension-order) routing:
# tile (i,j) of B words moves to PE (j,i).  Following the max-congested-link principle
# used for the wafer-scale FFT all-to-all (Orenes-Vera et al., ICS'23): the time is
# bounded by the most loaded link.  With XY routing the horizontal link (c,c+1) of row i
# carries the messages of all j on the far side of c, at most N-1 of them, and the
# vertical links likewise -> max load (N-1)*B words; distance 2(N-1); one message per PE.
# ----------------------------------------------------------------------------
def transpose_grid(N: int, B: float) -> float:
    if N == 1:
        return 0.0
    C = B                                   # each PE sends one tile and receives one
    E_over_N = (N - 1) * B                  # most loaded link (per direction)
    L = 2 * (N - 1)
    return max(C, E_over_N + L) + 2 * TR + 1


def transpose_grid_rect(h: int, w: int, B_src: float) -> float:
    """h x w grid, source tiles of B_src words: use the larger dimension for congestion."""
    N = max(h, w)
    return transpose_grid(N, B_src)


# ----------------------------------------------------------------------------
# AllReduce family (1D, P PEs, B words).  Reduce-then-broadcast and ring are from
# HPDC'24; reduce-scatter + allgather (Rabenseifner) and chunk-pipelined free-root
# trees are the shapes TACCL/SCCL-style synthesis usually lands on.  Still PARTIAL:
# no general (chunk, step, link) synthesis.
# ----------------------------------------------------------------------------
def allreduce_reduce_bcast(P: int, B: float) -> float:
    return reduce_line(P, B) + broadcast_line(P, B)


def allreduce_ring(P: int, B: float) -> float:
    return 2 * (P - 1) * B / P + 4 * P - 6 + 2 * (P - 1) * STAGE


def allreduce_rs_ag(P: int, B: float) -> float:
    """reduce-scatter (P pipelined chain reduces of B/P words to P different roots) then
    allgather (every PE floods its B/P piece)."""
    return reduce_scatter_line(P, B) + allgather_line(P, max(1.0, B / P))


def allreduce_chunked_trees(P: int, B: float, q: int = 4) -> float:
    """split the vector into q chunks; each chunk is reduced by a free-root tree to a
    different root and broadcast from there; chunks pipeline so the per-chunk depth is
    paid once and contention is on B/q-word messages."""
    b = B / q
    t_red = auto_gen_free_root(P, b) if P <= 64 else min(two_phase(P, b), tree(P, b), chain(P, b))
    return t_red + (q - 1) * max(b, 1.0) * 2 + broadcast_line(P, b) + (q - 1) * b


def allreduce_best(P: int, B: float):
    cands = {"reduce+bcast": allreduce_reduce_bcast(P, B), "ring": allreduce_ring(P, B),
             "rs+ag": allreduce_rs_ag(P, B), "chunked-trees": allreduce_chunked_trees(P, B)}
    best = min(cands, key=cands.get)
    return best, cands
