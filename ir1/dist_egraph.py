"""
IR2 v0.3: the mapping layer as a SECOND e-graph over distribution-typed values.

Values live on one PE group (h x w) and carry a distribution [row mode, col mode]
with modes MC (blocked by PE row), MR (blocked by PE column), STAR (replicated), and a
partial-sum state (PROW: unreduced along the PE row, PCOL: along the PE column).
Abstract ops (dgemm, dtrsm, dinv, dadd, dsub, dneg) take and return [MC,MR] values.

Rules (after DxTer):
  refinements  : abstract op -> redistributions + a LOCAL kernel (+ reduce-scatter)
  optimizations: redist(redist(x,a,b),c,d) -> redist(x,c,d)   (inverse cancellation and
                 intermediate exposure in one rule); redist to [*,*] may go through
                 [MC,*] or [*,MR] so an intermediate can be shared (DxTer fig.6 d)
Hash-consing gives DxTer's "remove redundant redistribution" and "reuse" for free.

Typing (Python): every local kernel has a signature; the extracted term is checked.
Cost (Python): additive per node, dims propagated, group-shape dependent.
Extraction (Python): bottom-up DP over the serialized e-graph with the cost model.
"""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from egglog import *

# ----------------------------------------------------------------------------
# Language
# ----------------------------------------------------------------------------
class Mode(Expr):
    """distribution mode of one matrix dimension"""


@function
def MC() -> Mode: ...
@function
def MR() -> Mode: ...
@function
def STAR() -> Mode: ...


class D(Expr):
    """a distributed matrix value"""
    def __init__(self, name: StringLike) -> None: ...     # input, distributed [MC,MR]


# abstract (unmapped) operations: inputs and outputs are [MC,MR]
@function
def dgemm(a: D, b: D) -> D: ...
@function
def dtrsm(l: D, b: D) -> D: ...
@function
def dinv(l: D) -> D: ...
@function
def dadd(a: D, b: D) -> D: ...
@function
def dsub(a: D, b: D) -> D: ...
@function
def dneg(a: D) -> D: ...

# redistribution: result carries distribution [r, c]
@function
def redist(x: D, r: Mode, c: Mode) -> D: ...

# local kernels (name encodes the required input distributions)
@function
def lgemm_C(a: D, b: D) -> D: ...        # A[MC,*]  B[*,MR]  -> C[MC,MR]
@function
def lgemm_A(a: D, b: D) -> D: ...        # A[MC,MR] B[MR,*]  -> partial(row)
@function
def lgemm_B(a: D, b: D) -> D: ...        # A[*,MC]  B[MC,MR] -> partial(col)
@function
def lgemm_summa(a: D, b: D) -> D: ...    # A[MC,MR] B[MC,MR] -> C[MC,MR]  SUMMA: N panel broadcasts
@function
def lgemm_cannon(a: D, b: D) -> D: ...   # A[MC,MR] B[MC,MR] -> C[MC,MR]  Cannon: N shift steps, wrap-around
@function
def lgemm_mesh(a: D, b: D) -> D: ...     # A[MC,MR] B[MC,MR] -> C[MC,MR]  MeshGEMM: N two-hop interleaved shifts
@function
def lgemm_sched(a: D, b: D) -> D: ...    # A[MC,MR] B[MC,MR] -> C[MC,MR]  best v0.4 schedule (circulation / 3D / non-square)
@function
def rs_row(p: D) -> D: ...               # partial(row) -> [MC,MR]   (reduce-scatter along PE rows)
@function
def rs_col(p: D) -> D: ...               # partial(col) -> [MC,MR]
@function
def ltrsm_rep(l: D, b: D) -> D: ...      # L[*,*]   B[*,MR]  -> X[*,MR]   (each PE column solves its columns)
@function
def ltrsm_pipe(l: D, b: D) -> D: ...     # L[MC,MR] B[MC,*]  -> X[MC,*]   (h pipelined row stages)
@function
def ltrsm_2d(l: D, b: D) -> D: ...       # L[MC,MR] B[MC,MR] -> X[MC,MR]  (2D blocked substitution: no redist, least memory)
@function
def linv_rep(l: D) -> D: ...             # L[*,*] -> Linv[*,*]  (every PE inverts redundantly)
@function
def linv_pipe(l: D) -> D: ...            # L[MC,MR] -> Linv[MC,MR]
@function
def ladd(a: D, b: D) -> D: ...           # same dist -> same dist
@function
def lsub(a: D, b: D) -> D: ...
@function
def lneg(a: D) -> D: ...


def build_rules():
    a, b, l, x = vars_("a b l x", D)
    r1, c1, r2, c2 = vars_("r1 c1 r2 c2", Mode)
    return [
        # ---- refinements (DxTer "parallelization refinements") ----
        rewrite(dgemm(a, b)).to(lgemm_C(redist(a, MC(), STAR()), redist(b, STAR(), MR()))),
        rewrite(dgemm(a, b)).to(rs_row(lgemm_A(a, redist(b, MR(), STAR())))),
        rewrite(dgemm(a, b)).to(rs_col(lgemm_B(redist(a, STAR(), MC()), b))),
        rewrite(dgemm(a, b)).to(lgemm_summa(a, b)),
        rewrite(dgemm(a, b)).to(lgemm_cannon(a, b)),
        rewrite(dgemm(a, b)).to(lgemm_mesh(a, b)),
        rewrite(dgemm(a, b)).to(lgemm_sched(a, b)),
        rewrite(dtrsm(l, b)).to(redist(ltrsm_rep(redist(l, STAR(), STAR()), redist(b, STAR(), MR())), MC(), MR())),
        rewrite(dtrsm(l, b)).to(redist(ltrsm_pipe(l, redist(b, MC(), STAR())), MC(), MR())),
        rewrite(dtrsm(l, b)).to(ltrsm_2d(l, b)),
        rewrite(dinv(l)).to(redist(linv_rep(redist(l, STAR(), STAR())), MC(), MR())),
        rewrite(dinv(l)).to(linv_pipe(l)),
        rewrite(dadd(a, b)).to(ladd(a, b)),
        rewrite(dsub(a, b)).to(lsub(a, b)),
        rewrite(dneg(a)).to(lneg(a)),
        # ---- optimizations (DxTer "redistribution optimizations") ----
        # a redistribution of a redistribution is a redistribution of the original
        rewrite(redist(redist(x, r1, c1), r2, c2)).to(redist(x, r2, c2)),
        # a [*,*] can be reached through [MC,*] or [*,MR] (lets an intermediate be shared)
        rewrite(redist(x, STAR(), STAR())).to(redist(redist(x, MC(), STAR()), STAR(), STAR())),
        rewrite(redist(x, STAR(), STAR())).to(redist(redist(x, STAR(), MR()), STAR(), STAR())),
        # local kernels that already produce [*,MR] / [MC,*] / [*,*] : a redist back to
        # [MC,MR] is a free local discard, but it is still a redist node (cost 0).
    ]


# ----------------------------------------------------------------------------
# Typing and cost (Python side)
# ----------------------------------------------------------------------------
Dist = Tuple[str, str, str]   # (row mode, col mode, partial) ; partial in {"", "PROW", "PCOL"}
MCMR: Dist = ("MC", "MR", "")

SIG = {   # kernel -> (input dists..., output dist builder)
    "lgemm_C":    ((("MC", "STAR", ""), ("STAR", "MR", "")), lambda d: ("MC", "MR", "")),
    "lgemm_A":    ((("MC", "MR", ""), ("MR", "STAR", "")),  lambda d: ("MC", "MR", "PROW")),
    "lgemm_B":    ((("STAR", "MC", ""), ("MC", "MR", "")),  lambda d: ("MC", "MR", "PCOL")),
    "lgemm_summa":  ((("MC", "MR", ""), ("MC", "MR", "")),  lambda d: ("MC", "MR", "")),
    "lgemm_cannon": ((("MC", "MR", ""), ("MC", "MR", "")),  lambda d: ("MC", "MR", "")),
    "lgemm_mesh":   ((("MC", "MR", ""), ("MC", "MR", "")),  lambda d: ("MC", "MR", "")),
    "lgemm_sched":  ((("MC", "MR", ""), ("MC", "MR", "")),  lambda d: ("MC", "MR", "")),
    "rs_row":     ((("MC", "MR", "PROW"),),                 lambda d: ("MC", "MR", "")),
    "rs_col":     ((("MC", "MR", "PCOL"),),                 lambda d: ("MC", "MR", "")),
    "ltrsm_rep":  ((("STAR", "STAR", ""), ("STAR", "MR", "")), lambda d: ("STAR", "MR", "")),
    "ltrsm_pipe": ((("MC", "MR", ""), ("MC", "STAR", "")),  lambda d: ("MC", "STAR", "")),
    "ltrsm_2d":   ((("MC", "MR", ""), ("MC", "MR", "")),    lambda d: ("MC", "MR", "")),
    "linv_rep":   ((("STAR", "STAR", ""),),                 lambda d: ("STAR", "STAR", "")),
    "linv_pipe":  ((("MC", "MR", ""),),                     lambda d: ("MC", "MR", "")),
}
ALIGNED = {"ladd", "lsub", "lneg"}
ABSTRACT = {"dgemm", "dtrsm", "dinv", "dadd", "dsub", "dneg"}


@dataclass
class Group:
    """h x w PE group + hardware constants.  Defaults follow the WSE-2 spatial model of
    Luczynski et al. (HPDC'24): 1 cycle per hop, 1 word per link per cycle, ramp latency
    T_R = 2 so a software receive-and-forward stage costs 2*T_R + 1 = 5 cycles.
    gamma = 0.5 cycles/flop is the fp32 peak (one MAC per cycle); fp16 would be ~0.125."""
    h: int
    w: int
    alpha: float = 1.0        # per hop
    beta: float = 1.0         # cycles per word per link  (kept name for compatibility)
    gamma: float = 1.5        # cycles per flop (fp32, IPSJ'26 calibration)
    stage: float = 5.0        # 2*T_R + 1: a dependent receive/forward stage
    mem: int = 12000          # usable fp32 words per PE
    routes: int = 24


import collectives as _coll


def allgather_line(P: int, B: float, g: Group) -> float:
    """flooding-multicast allgather with the single-ramp-port contention term and the
    energy/links term (collectives.py, after Luczynski et al.)."""
    return _coll.allgather_line(P, B)


def redist_cost(src: Dist, dst: Dist, m: int, n: int, g: Group) -> float:
    """cost of moving an m x n matrix from distribution src to dst on an h x w group,
    derived from the index-set containment relations (Elemental App. A)."""
    if src[2]:
        return float("inf")           # a partial sum must be reduced, not redistributed
    if g.h * g.w == 1 or src == dst:
        return 0.0
    a, b = g.alpha, g.beta
    h, w = g.h, g.w
    sr, sc, _ = src
    dr, dc, _ = dst
    cost = 0.0
    # row dimension
    if sr == dr:
        pass
    elif dr == "STAR":                           # need all rows: allgather along the column
        if sr == "MC":   cost += allgather_line(h, (m / h) * (n if sc == "STAR" else n / w), g)
        else:            cost += allgather_line(w, (m / w) * (n if sc == "STAR" else n / h), g)
    elif sr == "STAR":                           # have all rows: local discard
        pass
    else:                                        # MC <-> MR : transpose of the grid (congestion model)
        cost += _coll.transpose_grid_rect(h, w, (m / min(h, w)) * (n if sc == "STAR" else n / max(h, w)))
    # column dimension
    if sc == dc:
        pass
    elif dc == "STAR":
        if sc == "MR":   cost += allgather_line(w, (m if dr == "STAR" else m / h) * (n / w), g)
        else:            cost += allgather_line(h, (m if dr == "STAR" else m / w) * (n / h), g)
    elif sc == "STAR":
        pass
    else:
        cost += _coll.transpose_grid_rect(h, w, (m if dr == "STAR" else m / h) * (n / min(h, w)))
    return cost


def reduce_line(P: int, B: float, g: Group) -> float:
    """best of star / chain / tree / two-phase / auto-gen tree (collectives.py)."""
    return _coll.reduce_line(P, B)


def reduce_scatter_line(P: int, B_total: float, g: Group) -> float:
    return _coll.reduce_scatter_line(P, B_total)


SCHED_CHOICE: Dict = {}      # (m,k,n,h,w) -> name of the v0.4 schedule chosen by lgemm_sched


def sched_gemm_cost(m: int, k: int, n: int, g: Group) -> float:
    """best v0.4 schedule for C = A B with A, B, C all [MC,MR] on the h x w group:
    circulation (K = max(h,w), handles non-square), SUMMA, and the 3D/2.5D layered family
    under the memory and color budgets.  Records the choice in SCHED_CHOICE."""
    import schedule_v4 as S4
    hw = S4.HW(alpha=g.alpha, link=g.beta, gamma=g.gamma, mem=g.mem)
    h, w = g.h, g.w
    best = (float("inf"), "none")
    K = max(h, w)
    if S4.family_valid(h, w, K, 1) and min(m, k, n) >= K:
        r = S4.analytic_circulation_cost(h, w, K, 1, 1, 1, 1, "interleave", "interleave", m, k, n, hw)
        if r["mem_ok"] and r["cost"] < best[0]:
            best = (r["cost"], f"circulation K={K} interleave")
    for c_r in (1, 2, 4, 8, 16):
        for c_c in (1, 2, 4, 8, 16):
            if c_r * c_c == 1 or h % c_r or w % c_c:
                continue
            for inl in ("local", "circ"):
                for layout in ("blocked", "interleaved"):
                    r = S4.analytic_3d_cost(h, w, c_r, c_c, inl, m, k, n, hw, layout=layout)
                    if r["cost"] < float("inf") and r["mem_ok"] and r["colors_ok"] and r["cost"] < best[0]:
                        best = (r["cost"], f"3D c={c_r*c_c} ({c_r}x{c_c}) {inl} {layout}")
    SCHED_CHOICE[(m, k, n, h, w)] = best[1]
    return best[0]


def kernel_cost(op: str, dims: List[Tuple[int, int]], g: Group) -> float:
    h, w, a, b, c = g.h, g.w, g.alpha, g.beta, g.gamma
    if op == "lgemm_sched":
        (m, k), (_, n) = dims
        return sched_gemm_cost(m, k, n, g)
    if op == "lgemm_C":
        (m, k), (_, n) = dims; return c * 2 * (m / h) * k * (n / w)
    if op == "lgemm_A":
        (m, k), (_, n) = dims; return c * 2 * (m / h) * (k / w) * n
    if op == "lgemm_B":
        (m, k), (_, n) = dims; return c * 2 * m * (k / h) * (n / w)
    if op == "rs_row":
        (m, n), = dims; return reduce_scatter_line(w, (m / h) * n, g)
    if op == "rs_col":
        (m, n), = dims; return reduce_scatter_line(h, m * (n / w), g)
    if op in ("lgemm_summa", "lgemm_cannon", "lgemm_mesh"):
        (m, k), (_, n) = dims
        if h != w or min(m, k, n) < h:
            return float("inf")                      # shift family: square group, >=1 element per tile
        N = h
        tileA, tileB = m * k / (N * N), k * n / (N * N)
        compute = c * 2 * m * k * n / (N * N)
        # single ramp port: the A shift (x-axis) and the B shift (y-axis) cannot leave the
        # PE in the same cycle, so the per-step transfer is the SUM of both tiles
        words = tileA + tileB
        if op == "lgemm_summa":
            lat = N * a + 2 * 2.0                      # one multicast across N cores per panel
        elif op == "lgemm_cannon":
            lat = N * a + 2 * 2.0                      # wrap-around hop chain
        else:
            lat = 2 * a + 2 * 2.0                      # two-hop interleaved shift
        return N * (lat + words * b) + compute + lat
    if op == "ltrsm_rep":
        (n, _), (_, r) = dims; return c * n * n * (r / w)
    if op == "ltrsm_pipe":
        # h row-stages: broadcast the diagonal block along the row, solve locally, pass X_i down
        (n, _), (_, r) = dims
        if h * w == 1:
            return c * n * n * r
        per_stage = (_coll.broadcast_line(w, (n / h) * (n / w)) + _coll.broadcast_line(h, (n / h) * r) + _coll.STAGE)
        return c * n * n * r / (h * w) + h * per_stage
    if op == "ltrsm_2d":
        # h row-stages; stage i: PE row i broadcasts its diagonal L block along the row
        # (multicast), solves its (n/h) x (r/w) block locally, then every PE row below
        # receives X_i (n/h x r/w words) down its column and updates.  Depth h.
        (n, _), (_, r) = dims
        if h * w == 1:
            return c * n * n * r
        per_stage = (_coll.broadcast_line(w, (n / h) * (n / w)) +
                     _coll.broadcast_line(h, (n / h) * (r / w)) + _coll.STAGE)
        return c * n * n * r / (h * w) + h * per_stage
    if op == "linv_rep":
        (n, _), = dims; return c * n ** 3 / 3
    if op == "linv_pipe":
        (n, _), = dims
        if h * w == 1:
            return c * n ** 3 / 3
        per_stage = (_coll.broadcast_line(w, (n / h) * (n / w)) + _coll.broadcast_line(h, (n / h) * (n / w)) + _coll.STAGE)
        return c * n ** 3 / (3 * h * w) + h * per_stage
    if op in ALIGNED:
        (m, n) = dims[0]; return c * m * n / (h * w)
    raise ValueError(op)


# ----------------------------------------------------------------------------
# Serialized e-graph helpers, typing, extraction
# ----------------------------------------------------------------------------
class EG:
    def __init__(self, eg: EGraph, root_let, shapes: Dict[str, Tuple[int, int]]):
        j = json.loads(eg._serialize().to_json())
        self.nodes = j["nodes"]
        self.cls_of = {nid: n["eclass"] for nid, n in self.nodes.items()}
        self.by_cls: Dict[str, List[Tuple[str, dict]]] = {}
        for nid, n in self.nodes.items():
            self.by_cls.setdefault(n["eclass"], []).append((nid, n))
        self.shapes = shapes
        pointed = {self.cls_of[c] for n in self.nodes.values() for c in n["children"]}
        roots = [c for c in self.by_cls if c not in pointed and self.by_cls[c][0][1]["children"]]
        self.root = roots[0]

    def op(self, n):
        return n["op"].strip('"')

    def lit(self, nid):      # string literal child
        return self.by_cls[self.cls_of[nid]][0][1]["op"].strip('"')

    def mode_of(self, nid) -> str:
        return self.op(self.by_cls[self.cls_of[nid]][0][1])   # MC / MR / STAR


# term = nested tuple (op, children...) or ("D", name) / modes as strings
def shape_of(term, shapes):
    op = term[0]
    if op == "D":
        return shapes[term[1]]
    if op == "redist":
        return shape_of(term[1], shapes)
    if op in ("lgemm_C", "lgemm_A", "lgemm_B", "lgemm_summa", "lgemm_cannon", "lgemm_mesh", "lgemm_sched", "dgemm"):
        return (shape_of(term[1], shapes)[0], shape_of(term[2], shapes)[1])
    if op in ("ltrsm_rep", "ltrsm_pipe", "ltrsm_2d", "dtrsm"):
        return shape_of(term[2], shapes)
    if op in ("rs_row", "rs_col", "linv_rep", "linv_pipe", "dinv", "lneg", "dneg"):
        return shape_of(term[1], shapes)
    if op in ("ladd", "lsub", "dadd", "dsub"):
        return shape_of(term[1], shapes)
    raise ValueError(op)


def typecheck(term) -> Dist:
    """returns the distribution of the term; raises TypeError on a violation."""
    op = term[0]
    if op == "D":
        return MCMR
    if op == "redist":
        src = typecheck(term[1])
        if src[2]:
            raise TypeError("redist of a partial sum")
        return (term[2], term[3], "")
    if op in ABSTRACT:
        for t in term[1:]:
            if typecheck(t) != MCMR:
                raise TypeError(f"{op} needs [MC,MR] inputs")
        return MCMR
    if op in ALIGNED:
        ds = [typecheck(t) for t in term[1:]]
        if any(d != ds[0] for d in ds) or ds[0][2]:
            raise TypeError(f"{op} needs aligned, reduced inputs; got {ds}")
        return ds[0]
    ins, out = SIG[op]
    ds = [typecheck(t) for t in term[1:]]
    if tuple(ds) != tuple(ins):
        raise TypeError(f"{op} expects {ins}, got {tuple(ds)}")
    return out(ds)


def words_per_pe(dist: Dist, m: int, n: int, g: Group) -> float:
    r = m / g.h if dist[0] == "MC" else (m / g.w if dist[0] == "MR" else m)
    c_ = n / g.w if dist[1] == "MR" else (n / g.h if dist[1] == "MC" else n)
    return r * c_


def kernel_mem_ok(op: str, in_dists: List[Dist], dims: List[Tuple[int, int]],
                  out_dist: Dist, out_shape: Tuple[int, int], g: Group) -> bool:
    total = sum(words_per_pe(d, *s, g) for d, s in zip(in_dists, dims))
    total += words_per_pe(out_dist, *out_shape, g)
    if op in ("lgemm_summa", "lgemm_cannon", "lgemm_mesh"):
        total += sum(words_per_pe(d, *s, g) for d, s in zip(in_dists, dims))   # shift/panel buffers
    if op == "lgemm_sched":
        return True                                   # the schedule's own memory check applies
    return total <= g.mem


def term_cost(term, shapes, g: Group) -> float:
    """additive cost of a (tree) term; shared subterms counted once."""
    seen = {}

    def go(t):
        key = id(t)
        if key in seen:
            return 0.0
        seen[key] = True
        op = t[0]
        if op == "D":
            return 0.0
        if op in ABSTRACT:
            return float("inf")
        if op == "redist":
            src = typecheck(t[1]); m, n = shape_of(t[1], shapes)
            return go(t[1]) + redist_cost(src, (t[2], t[3], ""), m, n, g)
        dims = [shape_of(c, shapes) for c in t[1:] if isinstance(c, tuple)]
        return sum(go(c) for c in t[1:] if isinstance(c, tuple)) + kernel_cost(op, dims, g)
    return go(term)


FREE_LEAVES: set = set()     # leaves that may be pre-placed in any distribution at zero cost


def extract(E: EG, g: Group):
    """bottom-up DP: best (cost, term, dist, shape) per e-class. Costs are additive and
    sharing is ignored during DP (DxTer did the same); the final term is re-costed with
    sharing. Iterates to a fixpoint to tolerate cycles."""
    best: Dict[str, Tuple[float, tuple, Dist, Tuple[int, int]]] = {}
    changed = True
    while changed:
        changed = False
        for c, ns in E.by_cls.items():
            for nid, n in ns:
                if n["op"].startswith('"'):
                    continue
                op = E.op(n)
                if op in ("MC", "MR", "STAR"):
                    continue
                if op == "D":
                    cand = (0.0, ("D", E.lit(n["children"][0])), MCMR, E.shapes[E.lit(n["children"][0])])
                elif op == "redist":
                    ch = E.cls_of[n["children"][0]]
                    if ch not in best:
                        continue
                    bc, bt, bd, bs = best[ch]
                    r, cm = E.mode_of(n["children"][1]), E.mode_of(n["children"][2])
                    rc = redist_cost(bd, (r, cm, ""), bs[0], bs[1], g)
                    if bt[0] == "D" and bt[1] in FREE_LEAVES and not bd[2]:
                        rc = 0.0                                   # pre-placed operand
                    if rc == float("inf"):
                        continue
                    cand = (bc + rc, ("redist", bt, r, cm), (r, cm, ""), bs)
                elif op in ABSTRACT:
                    continue
                else:
                    chs = [E.cls_of[x] for x in n["children"]]
                    if any(ch not in best for ch in chs):
                        continue
                    subs = [best[ch] for ch in chs]
                    ds = [s[2] for s in subs]
                    if op in ALIGNED:
                        if any(d != ds[0] for d in ds) or ds[0][2]:
                            continue
                        out = ds[0]
                    else:
                        ins, outf = SIG[op]
                        if tuple(ds) != tuple(ins):
                            continue
                        out = outf(ds)
                    term = (op, *[s[1] for s in subs])
                    dims = [s[3] for s in subs]
                    shape = shape_of(term, E.shapes)
                    if not kernel_mem_ok(op, ds, dims, out, shape, g):
                        continue
                    kc = kernel_cost(op, dims, g)
                    if kc == float("inf"):
                        continue
                    cost = sum(s[0] for s in subs) + kc
                    cand = (cost, term, out, shape)
                if c not in best or cand[0] < best[c][0] - 1e-9:
                    best[c] = cand
                    changed = True
    if E.root not in best:
        raise RuntimeError("no typed implementation found for the root")
    return best[E.root]


def pretty(term, depth=0) -> str:
    op = term[0]
    if op == "D":
        return term[1]
    if op == "redist":
        return f"{pretty(term[1])}→[{term[2]},{term[3]}]"
    return f"{op}({', '.join(pretty(t) for t in term[1:])})"


def saturate(root_expr, iters=20):
    eg = EGraph()
    for r in build_rules():
        eg.register(r)
    root = eg.let("root", root_expr)
    for _ in range(iters):
        if not eg.run(1).updated:
            break
    return eg, root
