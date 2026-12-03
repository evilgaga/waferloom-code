"""
IR2 v0.4: the mapping layer gets TIME.  A GEMM C = A B on an h x w PE group is a
stationary-C compute-shift SCHEDULE built from three primitives:

  k-blocks   : k is split into K blocks; A tile (i,t) is (m/h x k/K), B tile (t,j) is (k/K x n/w)
  holdings   : at step s, PE (i,j) holds A k-indices holdA(s,i,j) and B k-indices holdB(s,i,j);
               it computes C_ij += A_it B_tj for every t in both sets
  placement  : ring position -> physical PE, one permutation per axis (identity = Cannon,
               interleave = MeshGEMM); a tile that moves from logical column j' to j costs
               |pi(j) - pi(j')| hops

Correctness (verified, never assumed): every PE sees every t in holdA∩holdB at some step.
Cost per step (spatial model, Luczynski et al.): T = max(C, E/N + L) + stage, with
  C = words through the PE's single ramp port (sent + received), E/N = max directional
  link load x tile words, L = max hops of any move this step; plus local compute.
Memory: max tiles held per PE at any step.  Colors: distinct (axis, hop-length) patterns.

The schedule FAMILY searched here (skewed uniform shifts with layering and batching):
  holdA(s,i,j) = { t : (t - a*i - s*batch) mod K  in  { (j*batch + q) mod KA : q < batch } ... }
is written out concretely in `family()` below; Cannon, MeshGEMM, WaferLLM's lcm scheme
and the layered h|w scheme are all members.
"""
from __future__ import annotations

import itertools, math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Set, Tuple

TR = 2.0
STAGE = 2 * TR + 1


@dataclass
class HW:
    alpha: float = 1.0
    link: float = 1.0
    gamma: float = 0.5
    mem: int = 12000
    tile_gamma: bool = False       # if True, gamma = 1/rate + O_dsd/(bm*bn): the outer-product local kernel
                                   # fitted on the wse3 simulator (rate 1.141 elem/cycle, O_dsd 13.6 cycles)
    step_overhead: float = 0.0     # per-step fixed cost (async issue + task activation); ~700 on the wse3 sim
    dtype: str = "f32"             # "f16": two elements per wavelet (link cost per element halves) and the f16 DSR
                                   # kernel rate (probe on CS-3: 0.227 c/flop at 16^3, ~0.5 at 8^3)

    def gamma_for(self, bm: float, bn: float) -> float:
        if self.dtype == "f16":
            return 0.15 + 20.0 / max(1.0, bm * bn)      # 0.228 @16x16, 0.46 @8x8 (CS-3 dsrmap-@fmach probe)
        if self.tile_gamma:
            return 1 / 1.141 + 13.6 / max(1.0, bm * bn)
        return self.gamma

    @property
    def link_per_elem(self) -> float:
        return self.link * (0.5 if self.dtype == "f16" else 1.0)


def interleave(N: int) -> List[int]:
    """WaferLLM INTERLEAVE as a ring-position -> physical-position permutation."""
    def send_index(idx):
        s = min(idx + 2, N - 1) if idx % 2 == 0 else max(idx - 2, 0)
        if idx == N - 1 and N % 2 == 1:
            s = N - 2
        return s
    order, cur = [], 0
    for _ in range(N):
        order.append(cur); cur = send_index(cur)
    return order


def identity(N: int) -> List[int]:
    return list(range(N))


def interleave_stride(N: int, c: int) -> List[int]:
    """ring positions move by stride c each step; the ring splits into c cycles of length
    N/c (positions r, r+c, r+2c, ...).  Place each cycle interleaved in its own contiguous
    physical segment so every move is <= 2 hops."""
    assert N % c == 0
    L = N // c
    il = interleave(L)
    pi = [0] * N
    for r in range(c):
        for q in range(L):
            pi[r + c * q] = r * L + il[q]
    return pi


def replicated_family(h: int, w: int, K: int, c: int, place: str) -> "Schedule":
    """c-fold replication: PE(i,j) holds the c k-blocks c*(i+j+s)+q of A and of B; both
    move by c ring positions per step; K/c steps; memory x c.  (c=1: Cannon/MeshGEMM.)"""
    steps = K // c

    def holdA(s, i, j):
        return {(c * (i + j + s) + q) % K for q in range(c)}

    def holdB(s, i, j):
        return {(c * (i + j + s) + q) % K for q in range(c)}

    if place == "identity":
        pr, pc = identity(w), identity(h)
    elif place == "interleave":
        pr, pc = interleave(w), interleave(h)
    else:
        pr, pc = interleave_stride(w, c), interleave_stride(h, c)
    return Schedule(h, w, K, steps, holdA, holdB, pr, pc, name=f"replicated c={c} K={K} {place}")


# ----------------------------------------------------------------------------
# A schedule = (h, w, K, steps, holdA, holdB, placements)
# ----------------------------------------------------------------------------
@dataclass
class Schedule:
    h: int
    w: int
    K: int
    steps: int
    holdA: Callable[[int, int, int], Set[int]]     # (s, i, j) -> set of t
    holdB: Callable[[int, int, int], Set[int]]
    pi_row: List[int]                               # column ring position -> physical column
    pi_col: List[int]                               # row ring position -> physical row
    name: str = ""
    computes: Callable[[int, int, int], Set[int]] | None = None   # default: holdA & holdB
    _tabA: list = field(default_factory=list, repr=False)
    _tabB: list = field(default_factory=list, repr=False)
    _ownA: list = field(default_factory=list, repr=False)
    _ownB: list = field(default_factory=list, repr=False)

    def _build(self):
        if self._tabA:
            return
        h, w, S = self.h, self.w, self.steps
        self._tabA = [[[frozenset(self.holdA(s, i, j)) for j in range(w)] for i in range(h)] for s in range(S)]
        self._tabB = [[[frozenset(self.holdB(s, i, j)) for j in range(w)] for i in range(h)] for s in range(S)]
        self._ownA = [[{} for _ in range(h)] for _ in range(S)]
        self._ownB = [[{} for _ in range(w)] for _ in range(S)]
        for s in range(S):
            for i in range(h):
                for j in range(w):
                    for t in self._tabA[s][i][j]:
                        self._ownA[s][i].setdefault(t, []).append(j)
                    for t in self._tabB[s][i][j]:
                        self._ownB[s][j].setdefault(t, []).append(i)

    def comp(self, s, i, j):
        if self.computes is not None:
            return frozenset(self.computes(s, i, j))
        return self.A(s, i, j) & self.B(s, i, j)

    def A(self, s, i, j):
        return self._tabA[s][i][j] if s < self.steps else frozenset()

    def B(self, s, i, j):
        return self._tabB[s][i][j] if s < self.steps else frozenset()

    # -- correctness -----------------------------------------------------------
    def verify(self) -> Tuple[bool, str]:
        self._build()
        for i in range(self.h):
            for j in range(self.w):
                seen: Dict[int, int] = {}
                for s in range(self.steps):
                    for t in self.comp(s, i, j):
                        seen[t] = seen.get(t, 0) + 1
                missing = [t for t in range(self.K) if t not in seen]
                dup = [t for t, c in seen.items() if c > 1]
                if missing:
                    return False, f"PE({i},{j}) never sees t={missing[:4]}"
                if dup:
                    return False, f"PE({i},{j}) computes t={dup[:4]} twice"
        return True, "ok"

    # -- where a tile lives at step s (for move accounting) ---------------------
    def _owners_A(self, s, i, t):
        return self._ownA[s][i].get(t, [])

    def _owners_B(self, s, t, j):
        return self._ownB[s][j].get(t, [])

    # -- cost -------------------------------------------------------------------
    def cost(self, m: int, k: int, n: int, hw: HW, verbose=False) -> Dict:
        self._build()
        h, w, K = self.h, self.w, self.K
        wA = (m / h) * (k / K)
        wB = (k / K) * (n / w)
        total = 0.0
        maxmem = 0.0
        patterns = set()
        per_step = []
        for s in range(self.steps + 1):          # step `steps` = nothing; we account moves s-1 -> s
            # memory at step s
            if s < self.steps:
                mem = max(len(self.A(s, i, j)) * wA + len(self.B(s, i, j)) * wB
                          + (m / h) * (n / w)
                          for i in range(h) for j in range(w))
                maxmem = max(maxmem, mem)
            if s == 0:
                continue
            # moves from step s-1 to step s
            sent = {}; recv = {}; maxhop = 0
            load_row = {}; load_col = {}
            seen_send = set(); seen_link = set()
            for i in range(h):
                for j in range(w):
                    prevA, curA = self.A(s - 1, i, j), self.A(s, i, j)
                    for t in curA - prevA:          # tile arrived: find a previous owner in the row
                        owners = self._owners_A(s - 1, i, t)
                        if not owners:
                            return {"cost": math.inf, "why": f"A({i},{t}) appears from nowhere at step {s}"}
                        j0 = min(owners, key=lambda jj: abs(self.pi_row[j] - self.pi_row[jj]))
                        hop = abs(self.pi_row[j] - self.pi_row[j0])
                        maxhop = max(maxhop, hop)
                        if ("A", i, j0, t) not in seen_send:
                            seen_send.add(("A", i, j0, t)); sent[(i, j0)] = sent.get((i, j0), 0) + wA
                        recv[(i, j)] = recv.get((i, j), 0) + wA
                        a, b = sorted((self.pi_row[j0], self.pi_row[j]))
                        d = "r" if self.pi_row[j] > self.pi_row[j0] else "l"
                        for link in range(a, b):
                            key = ("A", i, link, d, j0, t)
                            if key not in seen_link:
                                seen_link.add(key); load_row[(i, link, d)] = load_row.get((i, link, d), 0) + wA
                        patterns.add(("row", self.pi_row[j] - self.pi_row[j0]))
                    prevB, curB = self.B(s - 1, i, j), self.B(s, i, j)
                    for t in curB - prevB:
                        owners = self._owners_B(s - 1, t, j)
                        if not owners:
                            return {"cost": math.inf, "why": f"B({t},{j}) appears from nowhere at step {s}"}
                        i0 = min(owners, key=lambda ii: abs(self.pi_col[i] - self.pi_col[ii]))
                        hop = abs(self.pi_col[i] - self.pi_col[i0])
                        maxhop = max(maxhop, hop)
                        if ("B", i0, j, t) not in seen_send:
                            seen_send.add(("B", i0, j, t)); sent[(i0, j)] = sent.get((i0, j), 0) + wB
                        recv[(i, j)] = recv.get((i, j), 0) + wB
                        a, b = sorted((self.pi_col[i0], self.pi_col[i]))
                        d = "d" if self.pi_col[i] > self.pi_col[i0] else "u"
                        for link in range(a, b):
                            key = ("B", j, link, d, i0, t)
                            if key not in seen_link:
                                seen_link.add(key); load_col[(j, link, d)] = load_col.get((j, link, d), 0) + wB
                        patterns.add(("col", self.pi_col[i] - self.pi_col[i0]))
            if s == self.steps:
                break
            C = max([sent.get(p, 0) + recv.get(p, 0) for p in set(sent) | set(recv)] or [0])
            EN = max(list(load_row.values()) + list(load_col.values()) or [0])
            comm = max(C * hw.link_per_elem, EN * hw.link_per_elem + maxhop * hw.alpha) + (STAGE if (sent or recv) else 0)
            # compute at step s
            comp = max(len(self.comp(s, i, j)) for i in range(h) for j in range(w))
            compute = hw.gamma * 2 * (m / h) * (k / K) * (n / w) * comp
            per_step.append((comm, compute, maxhop))
            total += comm + compute
        # step 0 compute
        comp0 = max(len(self.comp(0, i, j)) for i in range(h) for j in range(w))
        total += hw.gamma * 2 * (m / h) * (k / K) * (n / w) * comp0
        return {"cost": total, "mem": maxmem, "mem_ok": maxmem <= hw.mem, "steps": self.steps,
                "maxhop": max([p[2] for p in per_step] or [0]), "colors": len(patterns),
                "comm": sum(p[0] for p in per_step), "compute": total - sum(p[0] for p in per_step)}


# ----------------------------------------------------------------------------
# Schedule family
# ----------------------------------------------------------------------------
def family(h: int, w: int, K: int, a: int, b: int, batch: int, place_row: str, place_col: str,
           steps: int | None = None) -> Schedule:
    """Skewed uniform shifts with layering:
         A k-indices at PE(i,j), step s:  { t : (t - a*i - batch*s) mod K  in [j*batch .. j*batch+batch-1] mod K }
              -> each row of PEs holds the K blocks of its A row-block spread over the w columns,
                 `batch` consecutive blocks per PE, shifting by `batch` each step along the row
         B k-indices at PE(i,j), step s:  { t : (t - b*j - batch*s) mod K  in [i*batch .. i*batch+batch-1] mod K  +  layers }
              -> the K blocks of B's column-block spread over the h rows; when K > h*batch each
                 PE holds K/(h*batch) layers; shifting by `batch` each step along the column
    Cannon:    h=w=K, a=b=1, batch=1, identity placements.   MeshGEMM: + interleave.
    """
    steps = steps or math.ceil(K / batch)

    def holdA(s, i, j):
        # k-blocks of A's row-block i, spread over the w columns in runs of `batch`,
        # skewed by a*i, shifting by `batch` along the row each step (layered if K > w*batch)
        return {t for t in range(K) if (((t - a * i - batch * s) % K) // batch) % w == j}

    def holdB(s, i, j):
        return {t for t in range(K) if (((t - b * j - batch * s) % K) // batch) % h == i}

    pr = interleave(w) if place_row == "interleave" else identity(w)
    pc = interleave(h) if place_col == "interleave" else identity(h)
    return Schedule(h, w, K, steps, holdA, holdB, pr, pc,
                    name=f"K={K} a={a} b={b} batch={batch} row={place_row} col={place_col}")


def lcm_cost(h: int, w: int, m: int, k: int, n: int, hw: HW, place: str = "interleave") -> Dict:
    """WaferLLM's non-square handling: logical N x N Cannon grid, N = lcm(h, w), each
    physical PE emulating (N/h)*(N/w) logical PEs.  Same per-step model as Schedule.cost:
    per step every physical PE sends and receives its share of A and B (mk/(hw) + kn/(hw)
    words), the logical shift by one maps to one physical hop except at the wrap
    (w-1 or h-1 hops with identity, 2 with interleave); N steps."""
    N = math.lcm(h, w)
    wA_pe, wB_pe = m * k / (h * w), k * n / (h * w)
    C = 2 * (wA_pe + wB_pe)
    EN = max(wA_pe, wB_pe)
    hop = 2 if place == "interleave" else max(w, h) - 1
    comm_step = max(C * hw.link_per_elem, EN * hw.link_per_elem + hop * hw.alpha) + STAGE
    compute = hw.gamma * 2 * m * k * n / (h * w)
    mem = (m * k + k * n + m * n) / (h * w)
    return {"cost": N * comm_step + compute, "steps": N, "mem": mem, "maxhop": hop,
            "comm": N * comm_step, "compute": compute, "mem_ok": mem <= hw.mem}


def search(h: int, w: int, m: int, k: int, n: int, hw: HW, Ks=None, batches=(1, 2, 4),
           skews=None, verbose=False):
    """enumerate the family; return valid schedules sorted by cost."""
    Ks = Ks or sorted({w, h, math.lcm(h, w), 2 * w, 2 * h})
    results = []
    for K in Ks:
        for batch in batches:
            if K % batch:
                continue
            for a in sorted({1, batch} if skews is None else set(skews)):
                for b in sorted({1, batch} if skews is None else set(skews)):
                    for pr in ("identity", "interleave"):
                        for pc in ("identity", "interleave"):
                            S = family(h, w, K, a, b, batch, pr, pc)
                            ok, why = S.verify()
                            if not ok:
                                continue
                            c = S.cost(m, k, n, hw)
                            if c["cost"] < math.inf and c["mem_ok"]:
                                results.append((c["cost"], S.name, c))
    results.sort(key=lambda r: r[0])
    return results


# ----------------------------------------------------------------------------
# Analytic (closed-form) cost for the uniform families -- same per-step model as
# Schedule.cost, but O(1) instead of O(h*w*steps*K): needed to search 512x512 groups.
# ----------------------------------------------------------------------------
def _ring_maxhop(N: int, place: str) -> int:
    if N <= 1:
        return 0
    if place == "identity":
        return N - 1
    return 1 if N == 2 else 2


def family_valid(h, w, K, batch) -> bool:
    """validity condition of the skewed-shift family (a=b=batch), established by the
    explicit verifier on small cases: K must be a multiple of batch, every column must
    hold A blocks and every row B blocks, i.e. K/batch >= max(h, w)."""
    return K % batch == 0 and K // batch >= max(h, w)


def analytic_family_cost(h, w, K, batch, place_row, place_col, m, k, n, hw: HW) -> Dict:
    """skewed-shift family (a=b=batch): per step every PE forwards ALL its held tiles one
    ring position along each axis; nA = batch*ceil(K/(batch*w)) A tiles, nB similarly.
    Only meaningful when family_valid(h, w, K, batch)."""
    if not family_valid(h, w, K, batch):
        return {"cost": math.inf, "comm": math.inf, "compute": 0, "steps": 0, "maxhop": 0,
                "mem": math.inf, "mem_ok": False, "why": "invalid family parameters"}
    steps = K // batch
    wA = (m / h) * (k / K)
    wB = (k / K) * (n / w)
    nA = batch * math.ceil(K / (batch * w))
    nB = batch * math.ceil(K / (batch * h))
    C = 2 * (nA * wA + nB * wB)                     # single ramp port: sent + received
    EN = max(nA * wA, nB * wB)                      # one message per link per direction
    hop = max(_ring_maxhop(w, place_row), _ring_maxhop(h, place_col))
    comm_step = max(C * hw.link_per_elem, EN * hw.link_per_elem + hop * hw.alpha) + STAGE
    comm = (steps - 1) * comm_step
    compute = steps * hw.gamma * 2 * (m / h) * (k / K) * (n / w) * batch
    mem = nA * wA + nB * wB + (m / h) * (n / w)
    return _with_efficiency({"cost": comm + compute, "comm": comm, "compute": compute, "steps": steps,
                             "maxhop": hop, "mem": mem, "mem_ok": mem <= hw.mem}, h, w, m, k, n, hw)


def _with_efficiency(r: Dict, h, w, m, k, n, hw: HW) -> Dict:
    """add resource metrics: PE-cycles and utilization = useful flop / (PEs * cycles * peak)."""
    if r["cost"] == math.inf:
        r.update({"pe_cycles": math.inf, "util": 0.0}); return r
    pes = h * w
    peak_flop_per_cycle = 1.0 / hw.gamma
    r["pe_cycles"] = r["cost"] * pes
    r["util"] = (2.0 * m * k * n) / (pes * r["cost"] * peak_flop_per_cycle)
    return r


def analytic_replicated_cost(h, w, K, c, place, m, k, n, hw: HW) -> Dict:
    steps = K // c
    wA = (m / h) * (k / K)
    wB = (k / K) * (n / w)
    C = 2 * c * (wA + wB)
    EN = c * max(wA, wB)
    hop = max(_ring_maxhop(w // c if place == "identity" else w, place),
              _ring_maxhop(h // c if place == "identity" else h, place))
    comm_step = max(C * hw.link_per_elem, EN * hw.link_per_elem + hop * hw.alpha) + STAGE
    comm = (steps - 1) * comm_step
    compute = steps * hw.gamma * 2 * (m / h) * (k / K) * (n / w) * c
    mem = c * (wA + wB) + (m / h) * (n / w)
    return _with_efficiency({"cost": comm + compute, "comm": comm, "compute": compute, "steps": steps,
                             "maxhop": hop, "mem": mem, "mem_ok": mem <= hw.mem}, h, w, m, k, n, hw)


def analytic_lcm_cost(h, w, m, k, n, hw: HW, place="interleave") -> Dict:
    """same as lcm_cost but with the (steps-1) convention of Schedule.cost."""
    N = math.lcm(h, w)
    wA_pe, wB_pe = m * k / (h * w), k * n / (h * w)
    C = 2 * (wA_pe + wB_pe)
    EN = max(wA_pe, wB_pe)
    hop = 2 if place == "interleave" else max(w, h) - 1
    comm_step = max(C * hw.link_per_elem, EN * hw.link_per_elem + hop * hw.alpha) + STAGE
    compute = hw.gamma * 2 * m * k * n / (h * w)
    mem = (m * k + k * n + m * n) / (h * w)
    return _with_efficiency({"cost": (N - 1) * comm_step + compute, "steps": N, "mem": mem, "maxhop": hop,
                             "comm": (N - 1) * comm_step, "compute": compute, "mem_ok": mem <= hw.mem}, h, w, m, k, n, hw)


# ----------------------------------------------------------------------------
# UNIFIED FORM: ring-circulation schedules.
# Per axis the K k-blocks sit on a logical ring of R = K/d positions, d blocks per
# position, and move sigma positions per step.  Ring position p is hosted by physical
# index q when p == q (mod min(R, N)):  R == N  bijection (Cannon/MeshGEMM),
#                                      R  > N  folding, each PE hosts R/N positions (lcm scheme, layering),
#                                      R  < N  replication, each position on N/R PEs.
# A physical permutation (identity / interleave) decides hop lengths.  Known schemes:
#   Cannon      d=1, K=N, sigma=1, identity        MeshGEMM   d=1, K=N, sigma=1, interleave
#   layered     K=w, d=1 (R_A=w bijection, R_B=w folded on h rows)
#   replicated  K=N, d=c (R=N/c < N: every position on c PEs), skew=sigma=c
#   lcm scheme  K=lcm(h,w), d=1 (folded on both axes)
#   allgather   d=K (R=1: every PE hosts the single position = all blocks), sigma=0, 1 step
# ----------------------------------------------------------------------------
def circulation(h, w, K, dA, dB, a, b, sigA, sigB, placeA, placeB, steps=None) -> Schedule:
    assert K % dA == 0 and K % dB == 0
    RA, RB = K // dA, K // dB
    mA, mB = min(RA, w), min(RB, h)
    steps = steps or max(1, K // max(dA, dB))

    def holdA(s, i, j):
        return {t for t in range(K) if (((t - a * i - sigA * s) % K) // dA) % mA == j % mA}

    def holdB(s, i, j):
        return {t for t in range(K) if (((t - b * j - sigB * s) % K) // dB) % mB == i % mB}

    pr = interleave(w) if placeA == "interleave" else identity(w)
    pc = interleave(h) if placeB == "interleave" else identity(h)
    return Schedule(h, w, K, steps, holdA, holdB, pr, pc,
                    name=f"circ K={K} d=({dA},{dB}) skew=({a},{b}) sig=({sigA},{sigB}) {placeA}/{placeB}")


def _gamma(hw, bm, bn):
    return hw.gamma_for(bm, bn) if hasattr(hw, "gamma_for") else hw.gamma


def analytic_circulation_cost(h, w, K, dA, dB, sigA, sigB, placeA, placeB, m, k, n, hw: HW, steps=None) -> Dict:
    """closed form for a (verified) circulation schedule: blocks per PE per axis =
    d * ceil(R / N) (folding) or d (bijection / replication); all held blocks move one
    physical ring step per time step when sigma != 0."""
    RA, RB = K // dA, K // dB
    steps = steps or max(1, K // max(dA, dB))
    nA = dA * math.ceil(RA / w)
    nB = dB * math.ceil(RB / h)
    wA = (m / h) * (k / K)
    wB = (k / K) * (n / w)
    movA = nA * wA if sigA else 0.0
    movB = nB * wB if sigB else 0.0
    C = 2 * (movA + movB)
    EN = max(movA, movB)
    hop = max(_ring_maxhop(min(RA, w), placeA) if sigA else 0,
              _ring_maxhop(min(RB, h), placeB) if sigB else 0)
    comm_step = (max(C * hw.link_per_elem, EN * hw.link_per_elem + hop * hw.alpha) + STAGE) if (sigA or sigB) else 0.0
    comm = (steps - 1) * comm_step
    per_step_blocks = max(dA, dB)            # blocks computed per PE per step
    compute = steps * _gamma(hw, m / h, n / w) * 2 * (m / h) * (k / K) * (n / w) * per_step_blocks + steps * hw.step_overhead
    mem = nA * wA + nB * wB + (m / h) * (n / w)
    return _with_efficiency({"cost": comm + compute, "comm": comm, "compute": compute, "steps": steps,
                             "maxhop": hop, "mem": mem, "mem_ok": mem <= hw.mem}, h, w, m, k, n, hw)


# ----------------------------------------------------------------------------
# 3D / 2.5D family: the mesh is tiled into c = c_r * c_c LAYERS (sub-grids of
# h_l x w_l = h/c_r x w/c_c PEs).  Layer l owns k-slab l (k/c of the reduction
# dimension): A[:, slab l], B[slab l, :].  Inside a layer the GEMM on (m, k/c, n) runs
# either fully LOCALLY (each PE holds its whole A row-slab and B column-slab: the
# classic 3D algorithm, zero shifting) or as a 2D circulation with K_l = w_l blocks
# (2.5D-like, less memory, w_l shift steps).  Afterwards the c partial C's are
# reduce-scattered across layers: the c PEs at the same in-layer position form a
# c_r x c_c grid with physical spacing (h_l, w_l); each ends with 1/c of its tile,
# i.e. the same (m/h)(n/w) output tile as the 2D schedules.
# Communication lower bound (COSMA Thm 2): Q >= min{2mnk/(p sqrt S) + S, 3(mnk/p)^(2/3)}.
# ----------------------------------------------------------------------------
import collectives as _coll


def _rs_spaced(P: int, B: float, spacing: int, hw: HW) -> float:
    """reduce-scatter of B words over P PEs that are `spacing` hops apart on a line
    (pass-through static routes): the line model plus the extra hop latency."""
    if P == 1:
        return 0.0
    return _coll.reduce_scatter_line(P, B) + hw.alpha * spacing * (P - 1)


COLOR_BUDGET = 24
COLOR_RESERVE = 2            # host memcpy / control
_fab_cache: Dict = {}
INLAYER_COLORS = {"local": 0, "circ": 6}     # MeshGEMM-style circulation uses 6 routable colors
CHAIN_COLORS = 2             # a 1D chain reduce uses 2 colors (Luczynski et al. Sec 5.2)


def analytic_3d_cost(h, w, c_r, c_c, inlayer: str, m, k, n, hw: HW,
                     place: str = "interleave", layout: str = "blocked") -> Dict:
    """layout = 'blocked'     : each layer is a contiguous h_l x w_l sub-grid.  Cross-layer
                               partners are w_l (h_l) hops apart; the w_l (h_l) chains of a
                               physical row (column) interleave on the same links, so each
                               needs its own colors: with B available colors only
                               floor(B/2) chains can run at once -> the reduce runs in phases.
               'interleaved' : PE (x, y) belongs to layer (x mod c_c, y mod c_r).  Cross-layer
                               partners are adjacent (2 colors, no phases) but in-layer shifts
                               now span c_c (c_r) hops through other layers' PEs and need
                               distinct colors per layer residue."""
    c = c_r * c_c
    if h % c_r or w % c_c or k % c:
        return {"cost": math.inf, "why": "layers must tile the mesh and divide k"}
    h_l, w_l = h // c_r, w // c_c
    k_l = k // c
    C_pe = (m / h_l) * (n / w_l)
    if inlayer == "local":
        A_pe = (m / h_l) * k_l
        B_pe = k_l * (n / w_l)
        mem = A_pe + B_pe + C_pe
        inlayer_cost = _gamma(hw, m / h_l, n / w_l) * 2 * (m / h_l) * k_l * (n / w_l)
        comm_in, steps = 0.0, 1
        inlayer_colors = 0
    else:
        hop_stretch = max(c_r, c_c) if layout == "interleaved" else 1
        hw_l = HW(alpha=hw.alpha * hop_stretch, link=hw.link, gamma=hw.gamma, mem=hw.mem, tile_gamma=hw.tile_gamma, step_overhead=hw.step_overhead, dtype=hw.dtype)
        r = analytic_circulation_cost(h_l, w_l, w_l, 1, 1, 1, 1, place, place, m, k_l, n, hw_l)
        if r["cost"] == math.inf or min(m, k_l, n) < max(h_l, w_l):
            return {"cost": math.inf, "why": "in-layer circulation invalid"}
        A_pe = (m / h_l) * (k_l / w_l); B_pe = (k_l / w_l) * (n / w_l)
        mem = r["mem"] + (A_pe + B_pe)
        inlayer_cost = r["cost"]
        comm_in, steps = r["comm"], r["steps"]
        inlayer_colors = INLAYER_COLORS["circ"] * (max(c_r, c_c) if layout == "interleaved" else 1)
    # colors and phases from the fabric model (colors as objects, 4 switch positions each)
    import fabric as _fab
    cp = _fab_cache.get((h, w, c_r, c_c, inlayer, layout))
    if cp is None:
        cp = _fab.colors_and_phases(h, w, c_r, c_c, inlayer, layout)
        _fab_cache[(h, w, c_r, c_c, inlayer, layout)] = cp
    if not cp["ok"]:
        return {"cost": math.inf, "why": cp["why"], "colors": cp["colors"], "colors_ok": False, "mem": mem, "mem_ok": mem <= hw.mem}
    ph_in, ph_rows, ph_cols = cp["phases"]
    spacing_x = w_l if layout == "blocked" else 1
    spacing_y = h_l if layout == "blocked" else 1
    rs1 = _rs_spaced(c_c, C_pe, spacing_x, hw) * ph_rows
    rs2 = _rs_spaced(c_r, C_pe / c_c, spacing_y, hw) * ph_cols
    inlayer_cost = inlayer_cost + comm_in * (ph_in - 1)
    colors = cp["colors"]
    phases = (ph_rows, ph_cols)
    colors_ok = colors <= COLOR_BUDGET - COLOR_RESERVE
    cross = rs1 + rs2
    total = inlayer_cost + cross
    comm_words = steps * (A_pe + B_pe) + C_pe * (1 - 1 / c) + (m / h_l) * (n / w_l) / c
    p = h * w
    S = hw.mem
    cosma = min(2 * m * n * k / (p * math.sqrt(S)) + S, 3 * (m * n * k / p) ** (2 / 3))
    return _with_efficiency({"cost": total, "comm": comm_in + cross, "compute": hw.gamma * 2 * m * k * n / p,
                             "steps": steps, "mem": mem, "mem_ok": mem <= hw.mem, "layers": c,
                             "layer": (h_l, w_l), "cross": cross, "comm_words": comm_words,
                             "cosma_bound": cosma, "maxhop": 0, "colors": colors, "colors_ok": colors_ok,
                             "phases": phases, "layout": layout}, h, w, m, k, n, hw)


def summa(h, w, K, panel=1, place="identity") -> Schedule:
    """SUMMA (van de Geijn & Watts): A's k-blocks live at home columns (t mod w), B's at
    home rows; at step s the home column of block-run s multicasts it along every row and
    the home row multicasts B's run along every column; every PE computes the run.
    panel > 1 = PUMMA-style wider panels (fewer, larger broadcasts).  Memory: home tiles +
    one panel buffer per operand."""
    steps = math.ceil(K / panel)

    def run(s):
        return {t for t in range(s * panel, min(K, (s + 1) * panel))}

    def holdA(s, i, j):
        return {t for t in range(K) if t % w == j} | run(s)

    def holdB(s, i, j):
        return {t for t in range(K) if t % h == i} | run(s)

    def computes(s, i, j):
        return run(s)

    pr = interleave(w) if place == "interleave" else identity(w)
    pc = interleave(h) if place == "interleave" else identity(h)
    S = Schedule(h, w, K, steps, holdA, holdB, pr, pc, name=f"SUMMA K={K} panel={panel}", computes=computes)
    return S


# ----------------------------------------------------------------------------
# PER-STEP REDUCE primitive: C = A B^T with A (m x k), B (n x k) both [MC,MR] on h x w.
# k is split SPATIALLY over the w columns and never moves; A stays; B's n-blocks
# circulate along the column ring (h steps, interleave -> 2 hops); every step each PE
# computes a partial (m/h x n/h) product over its k-block and the w PEs of the row
# reduce-scatter it so block C(i, i+s) ends spread over the row.  This is WaferLLM's
# dist-GEMM-T; in the unified form it is "k spatial + stationary A + per-step reduce".
# ----------------------------------------------------------------------------
def verify_gemm_t(h, w):
    """every C block (i, i') must receive the partial products of all w k-blocks exactly once."""
    seen = {}
    for s in range(h):
        for i in range(h):
            for j in range(w):
                key = (i, (i + s) % h)
                seen.setdefault(key, []).append(j)
    for i in range(h):
        for ip in range(h):
            js = sorted(seen.get((i, ip), []))
            if js != list(range(w)):
                return False, f"C block ({i},{ip}) gets k-blocks {js}"
    return True, "ok"


def analytic_gemm_t_cost(h, w, m, k, n, hw: HW, place="interleave", reduce_every_step=True) -> Dict:
    if k < w or n < h or m < h:
        return {"cost": math.inf, "why": "dims < grid"}
    A_pe = (m / h) * (k / w)
    B_pe = (n / h) * (k / w)
    P_pe = (m / h) * (n / h)                        # partial product per step
    steps = h
    hop = _ring_maxhop(h, place)
    compute_step = _gamma(hw, m / h, n / h) * 2 * (m / h) * (n / h) * (k / w)
    shift_step = max(2 * B_pe * hw.link_per_elem, B_pe * hw.link_per_elem + hop * hw.alpha) + STAGE if h > 1 else 0.0
    rs_step = _coll.reduce_scatter_line(w, P_pe) if w > 1 else 0.0
    # single ramp port: the shift (y) and the reduce-scatter traffic (x) serialise at the PE
    comm_step = shift_step + rs_step
    comm = (steps - 1) * shift_step + steps * rs_step
    total = steps * compute_step + comm
    mem = A_pe + 2 * B_pe + P_pe + (m / h) * (n / w)   # A, B + shift buffer, partial, output
    colors = 6 + 2
    return _with_efficiency({"cost": total, "comm": comm, "compute": steps * compute_step, "steps": steps,
                             "maxhop": hop, "mem": mem, "mem_ok": mem <= hw.mem, "colors": colors,
                             "comm_words": (steps - 1) * B_pe + steps * P_pe * (1 - 1 / w) + A_pe + B_pe},
                            h, w, m, k, n, hw)


def analytic_transpose_then_gemm_cost(N, m, k, n, hw: HW) -> Dict:
    """alternative: transpose B on the grid (congestion model), then MeshGEMM A * (B^T)."""
    tile = (n / N) * (k / N)
    t_cost = _coll.transpose_grid(N, tile)
    r = analytic_circulation_cost(N, N, N, 1, 1, 1, 1, "interleave", "interleave", m, k, n, hw)
    out = dict(r); out["cost"] = r["cost"] + t_cost; out["comm"] = r["comm"] + t_cost
    out["transpose"] = t_cost
    return _with_efficiency(out, N, N, m, k, n, hw)
