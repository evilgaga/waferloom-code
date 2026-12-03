"""
Cost model v1, after WaferLLM's PLMR model (He et al., OSDI'25, Sec. 3.1 and 5.1).

Hardware parameters (placeholders until calibrated against WaferLLM Fig. 9):
  alpha  : per-hop forwarding latency when a static route exists (cycles)
  beta   : per-routing-stage latency when a message must be received and re-sent
           by software at an intermediate core (cycles); alpha < beta
  gamma  : cycles per flop per PE  (WSE-2: one MAC per cycle -> 1 cycle per 2 flop... we
           keep gamma per flop and let calibration fix it)
  link   : cycles per 32-bit word per link (WSE-2 router: one word per cycle)
  mem    : usable words per PE (48 KB = 12,288 fp32 words; we leave 12,000)
  routes : routing paths (colors) a PE may use (WSE-2: < 2^5; 24 routable colors)

GEMM on an N x N group, C(m x n) = A(m x k) B(k x n), tiles (m/N x k/N), (k/N x n/N):
  variant     steps  latency/step              words/PE/step          mem/PE (words)             routes
  allgather   1      (N-1)*a ring shifts       full row+col blocks    mk/N + kn/N + mn/N^2       4
  summa       N      N*a multicast bcast       (mk + kn)/N^2          (mk+kn+mn)/N^2 + 2 panels  4
  cannon      N      N*a  (wrap-around)        (mk + kn)/N^2          (mk+kn+mn)/N^2 + 2 bufs    4
  meshgemm    N      2*a  (interleaved ring)   (mk + kn)/N^2          same as cannon             6
Step time = latency + words*link + compute (no overlap; conservative, same for all).
A variant is infeasible when mem or routes exceed the budget (cost = inf).
"""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))

from dataclasses import dataclass
from typing import Dict, Tuple

INF = float("inf")


@dataclass
class HW:
    alpha: float = 2.0
    beta: float = 30.0
    gamma: float = 1.0
    link: float = 1.0
    mem: int = 12000
    routes: int = 24


def _latency_bcast(N: int, hw: HW, routes_needed: int) -> float:
    """row/column broadcast or allgather over N cores: static routes if they fit the
    budget (alpha per hop), otherwise relayed by software (alpha+beta per stage)."""
    if routes_needed <= hw.routes:
        return N * hw.alpha
    return N * (hw.alpha + hw.beta)


def gemm_variant_cost(variant: str, m: int, k: int, n: int, N: int, hw: HW) -> Tuple[float, Dict]:
    """returns (cost, detail). N x N group. Shift variants need a square group."""
    a, b, g, L = hw.alpha, hw.beta, hw.gamma, hw.link
    compute = g * 2 * m * k * n / (N * N)            # total local compute per PE
    tileA, tileB, tileC = m * k / (N * N), k * n / (N * N), m * n / (N * N)
    if variant == "allgather":
        # ring allgather along rows (A) and columns (B): N-1 one-hop shift steps each,
        # 2 colors per axis; then ONE local GEMM on the gathered row/column blocks
        routes = 4
        mem = m * k / N + k * n / N + tileC
        lat = (N - 1) * a
        words = (m * k / N) * (N - 1) / N + (k * n / N) * (N - 1) / N   # received per PE
        cost = lat + words * L + compute
    elif variant == "summa":
        # per step: broadcast one A panel along the row and one B panel along the column
        # via static multicast routes (one color each, reused across steps with switches);
        # a broadcast across N cores is N hops of alpha
        routes = 4
        mem = tileA + tileB + tileC + 2 * (tileA + tileB)             # double-buffered panels
        lat = N * a
        words = tileA + tileB                                        # per step
        cost = N * (lat + words * L) + compute
    elif variant == "cannon":
        routes = 4
        mem = tileA + tileB + tileC + (tileA + tileB)
        lat = N * a                                                  # wrap-around N hops
        words = tileA + tileB
        cost = N * (lat + words * L) + compute + N * a               # + initial alignment
    elif variant == "meshgemm":
        routes = 6
        mem = tileA + tileB + tileC + (tileA + tileB)
        lat = 2 * a                                                  # two-hop interleaved shift
        words = tileA + tileB
        cost = N * (lat + words * L) + compute + 2 * a               # + alignment
    else:
        raise ValueError(variant)
    feasible = mem <= hw.mem and routes <= hw.routes and min(m, k, n) >= N   # a tile needs >= 1 element per dim
    detail = {"compute": compute, "comm": cost - compute, "mem": mem, "routes": routes,
              "feasible": feasible, "N": N}
    return (cost if feasible else INF), detail


VARIANTS = ("allgather", "summa", "cannon", "meshgemm")


def best_variant(m, k, n, N, hw: HW):
    rows = {v: gemm_variant_cost(v, m, k, n, N, hw) for v in VARIANTS}
    best = min(rows, key=lambda v: rows[v][0])
    return best, rows
