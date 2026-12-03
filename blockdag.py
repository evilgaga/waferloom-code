"""
blockdag.py -- the generic front end and scheduler (2026-11-24).

A computation is written as BLOCK-LEVEL EQUATIONS in sequential order (the front end, class BlockDAG):

    g = BlockDAG()
    for k in range(nb):
        g.op("chol", [A(k,k)], [L(k,k)], flops=b**3/3)
        for i in range(k+1, nb): g.op("trsmrt", [L(k,k), A(i,k)], [L(i,k)], flops=b**3)
        for i ...: for j ...: g.op("gemm_nt", [L(i,k), L(j,k), A(i,j)], [A(i,j)], flops=2*b**3)

Blocks are the same tuples the dataflow IR uses (("A", i, j)); an op whose output is also an input updates the
block IN PLACE.  Dependencies come from the sequential order: read-after-write (last writer), write-after-write
and write-after-read (in-place).  Nothing here knows what "chol" means -- the op name only selects the local
kernel in localgen / the numpy semantics in interp_numpy.

The generic scheduler (schedule()) adds the two mapping-layer decisions and produces a dataflow.DFSchedule:
    place : block -> PE        (cyclic_home, blocked_home, or any function)   -- owner computes: an op runs at
                               the home of its first output
    order : levels             ASAP longest-path levels (default); each level becomes one or two steps
Communication is DERIVED, never written: for every (block version, consumer set) the planner issues one row
multicast to consumers on the producer's row, one column multicast to consumers on its column, and for the rest
forwards through an ANCHOR PE (the producer's row x the consumer's column), which then multicasts down that
column in the following step.  That is the hand-written chol_2d trick ("the diagonal PE relays L_ki"), now a rule.

Validation: schedule(cholesky_dag(nb), cyclic_home) reproduces dataflow.chol_2d's comm volume and numpy result;
the same scheduler with trsm_dag / gemm_dag / lu_dag needs no per-algorithm code.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Callable, Optional
import dataflow as DF

Block = Tuple
PE = Tuple[int, int]


@dataclass
class Op:
    name: str
    ins: List[Block]
    outs: List[Block]
    flops: float
    idx: int = 0


class BlockDAG:
    def __init__(self, name: str = "dag"):
        self.name = name; self.ops: List[Op] = []; self.inputs: Set[Block] = set()
        self._writers: Dict[Block, int] = {}; self._readers: Dict[Block, List[int]] = {}
        self.deps: Dict[int, Set[int]] = {}
        self.versions: Dict[Tuple[Block, int], int] = {}        # (block, writer op) -> version number

    def input(self, *blocks: Block):
        for b in blocks: self.inputs.add(b)

    def op(self, name: str, ins: List[Block], outs: List[Block], flops: float):
        i = len(self.ops); o = Op(name, list(ins), list(outs), flops, i); self.ops.append(o)
        d: Set[int] = set()
        for b in ins:
            if b in self._writers: d.add(self._writers[b])                 # RAW
            elif b not in self.inputs: raise ValueError(f"op {i} {name} reads {b} which nothing produced")
            self._readers.setdefault(b, []).append(i)
        for b in outs:
            if b in self._writers: d.add(self._writers[b])                 # WAW
            for r in self._readers.get(b, []):                              # WAR (in place)
                if r != i: d.add(r)
            self._readers[b] = [i] if b in ins else []
            self._writers[b] = i
        d.discard(i); self.deps[i] = d
        return o

    def final_blocks(self) -> Set[Block]:
        """blocks whose last version is never overwritten: the outputs"""
        return set(self._writers)

    TRANSPARENT = ("view",)      # zero-cost aliasing ops: they take the level of their producer instead of one below it
    TRANSPARENT_SUFFIX = ("_reflect",)   # tiny in-place touch-ups of a frame (an edge PE's reflective ghosts): same level as
                                         # the producer, so edge and interior PEs stay level-aligned across the exchange

    @classmethod
    def is_transparent(cls, name: str) -> bool:
        return name in cls.TRANSPARENT or any(x in name for x in cls.TRANSPARENT_SUFFIX)

    def levels(self) -> List[int]:
        """ASAP levels.  A transparent op (a `view` of a frame, emitted as nothing: the send reads the frame through a
        DSD) sits at the level of the op that wrote its input, so an exchange round is one level (comm + land) and not
        two (phase fusion, 2026-12-02: the heat body went from 18 steps to 6 per two time steps)."""
        lv = [0] * len(self.ops)
        for o in self.ops:
            deps = self.deps[o.idx]
            lv[o.idx] = (max((lv[d] for d in deps), default=0)) if self.is_transparent(o.name) else 1 + max((lv[d] for d in deps), default=-1)
        return lv


# ----------------------------------------------------------------------------------------- scheduler
def schedule(g: BlockDAG, h: int, w: int, place: Callable[[Block], PE], b: int = 1, block_words=None, name: str = "", shapes: Dict[str, Tuple[int, int]] = None) -> DF.DFSchedule:
    """owner-computes + derived communication + ASAP levels -> DFSchedule.
    shapes: {matrix name: (rows, cols)} tile shape per matrix (rectangular tiles); b is the legacy square size."""
    home = place
    for bk in g.inputs:
        y, x = home(bk)
        if not (0 <= y < h and 0 <= x < w): raise ValueError(f"placement puts {bk} at {(y, x)} outside the {h}x{w} grid")
    lv = g.levels(); L = max(lv) + 1 if lv else 0
    by_level: Dict[int, List[Op]] = {}
    for o in g.ops: by_level.setdefault(lv[o.idx], []).append(o)
    # where does each (block, version) live?  version = index of the op that wrote it (-1 = input)
    writer_of: Dict[Block, int] = {}
    steps: List[DF.Step] = []; required = set(); final = g.final_blocks()
    writes: Dict[Block, int] = {}
    for o in g.ops:
        for bk in o.outs: writes[bk] = writes.get(bk, 0) + 1
    for l in range(L):
        ops = by_level[l]
        # 1. collect, per (block, version), the consumer PEs at this level
        need: Dict[Tuple[Block, int], Set[PE]] = {}
        for o in ops:
            pe = home(o.outs[0])
            assert all(home(x) == pe for x in o.outs), f"op {o.name}: outputs must share a home under this placement"
            for bk in o.ins:
                v = writer_of.get(bk, -1); src = home(bk)        # owner computes: every block lives at its home
                if pe != src: need.setdefault((bk, v), set()).add(pe)
        # 2. plan communication: row casts (+ anchors) in step A, column casts in step B, ops in step B
        sA, sB = DF.Step(), DF.Step()
        for (bk, v), dests in need.items():
            src = home(bk)
            rows = sorted(d for d in dests if d[0] == src[0] and d != src)
            cols = sorted(d for d in dests if d[1] == src[1] and d != src)
            rest = sorted(d for d in dests if d[0] != src[0] and d[1] != src[1])
            anchors: Dict[int, List[PE]] = {}
            for d in rest: anchors.setdefault(d[1], []).append(d)
            row_dests = set(rows) | {(src[0], c) for c in anchors}
            if row_dests: sA.comms.append((bk, src, "row", sorted(row_dests)))
            if cols: sB.comms.append((bk, src, "col", cols))
            for c, ds in anchors.items():
                anchor = (src[0], c)
                sB.comms.append((bk, anchor, "col", sorted(set(ds) - {anchor})))
        for o in ops:
            pe = home(o.outs[0])
            sB.op(pe, o.name, o.flops, o.ins, o.outs)
            for bk in o.outs:
                writer_of[bk] = o.idx
                if bk in final and g._writers[bk] == o.idx and writes[bk] == 1: required.add((pe, o.name, bk))   # verify counts (pe, op, block) once
        if sA.comms: steps.append(sA)
        steps.append(sB)
    S = DF.DFSchedule(h, w, b, home, set(g.inputs), steps, required, name=name or f"{g.name} generic {h}x{w}")
    if shapes:
        S.shapes = dict(shapes)
        def _bw(blk):
            v = DF.parse_view(blk[0])
            return v[2] * v[4] * DF.view_frames(blk[0])[0] if v else shapes[blk[0]][0] * shapes[blk[0]][1]
        S.block_words = _bw
    elif block_words: S.block_words = block_words
    return S


# ----------------------------------------------------------------------------------------- algorithm front ends
# (these are the EQUATIONS of each algorithm -- the only per-algorithm text -- not schedules)
def cholesky_dag(nb: int, b: int) -> BlockDAG:
    g = BlockDAG("chol")
    g.input(*[("A", i, j) for i in range(nb) for j in range(i + 1)])
    for k in range(nb):
        g.op("chol", [("A", k, k)], [("L", k, k)], b ** 3 / 3)
        for i in range(k + 1, nb): g.op("trsmrt", [("L", k, k), ("A", i, k)], [("L", i, k)], b ** 3)
        for i in range(k + 1, nb):
            for j in range(k + 1, i + 1):
                g.op("syrk" if i == j else "gemm", [("L", i, k), ("L", j, k), ("A", i, j)], [("A", i, j)], (1 if i == j else 2) * b ** 3)
    return g


def trsm_dag(nb_rows: int, nb_cols: int, b: int) -> BlockDAG:
    """X = L^{-1} B, L lower-triangular blocked, B with nb_cols block columns"""
    g = BlockDAG("trsm")
    g.input(*[("L", i, j) for i in range(nb_rows) for j in range(i + 1)], *[("B", i, j) for i in range(nb_rows) for j in range(nb_cols)])
    for i in range(nb_rows):
        for j in range(nb_cols):
            for k in range(i): g.op("gemm_sub", [("L", i, k), ("X", k, j), ("B", i, j)], [("B", i, j)], 2 * b ** 3)
            g.op("trsm", [("L", i, i), ("B", i, j)], [("X", i, j)], b ** 3)
    return g


def gemm_dag(mb: int, kb: int, nb: int, b: int) -> BlockDAG:
    g = BlockDAG("gemm")
    g.input(*[("A", i, k) for i in range(mb) for k in range(kb)], *[("B", k, j) for k in range(kb) for j in range(nb)], *[("C", i, j) for i in range(mb) for j in range(nb)])
    for k in range(kb):
        for i in range(mb):
            for j in range(nb): g.op("gemm_add", [("A", i, k), ("B", k, j), ("C", i, j)], [("C", i, j)], 2 * b ** 3)
    return g


def lu_dag(nb: int, b: int) -> BlockDAG:
    """blocked LU without pivoting: A_kk <- packed L and U by the tile kernel 'lu'; U_kj = L_kk^{-1} A_kj (unit-lower
    solve); L_ik = A_ik U_kk^{-1}; A_ij -= L_ik U_kj.  The three tile kernels come from tilegen (vectorised from
    their scalar definitions); attach them with tiles_for()."""
    g = BlockDAG("lu")
    g.input(*[("A", i, j) for i in range(nb) for j in range(nb)])
    for k in range(nb):
        g.op("lu", [("A", k, k)], [("A", k, k)], 2 * b ** 3 / 3)                 # in place: A_kk <- packed L and U
        for j in range(k + 1, nb): g.op("trsm_lu", [("A", k, k), ("A", k, j)], [("U", k, j)], b ** 3)
        for i in range(k + 1, nb): g.op("trsm_ru", [("A", k, k), ("A", i, k)], [("L", i, k)], b ** 3)
        for i in range(k + 1, nb):
            for j in range(k + 1, nb): g.op("gemm_sub", [("L", i, k), ("U", k, j), ("A", i, j)], [("A", i, j)], 2 * b ** 3)
    return g


def tiles_for(S: DF.DFSchedule, names, b=None):
    """attach tilegen kernels to a schedule: one INSTANCE per (op name, block shapes) actually used by the ops.
    S.tiles  : instance key -> Kernel          S.tile_of : (op name, shapes) -> instance key
    S.op_cycles(name, ins, outs) prices an op with the instance's tilegen cost (used by cost_dag)."""
    import tilegen
    shapes = getattr(S, "shapes", None)
    nm = lambda blk: (blk.split("_")[0] if isinstance(blk, str) else blk[0])      # block tuple or its "name_i_j" string
    def _shape_view(name):
        v = DF.parse_view(name)
        return (v[2], v[4]) if v else shapes[name]
    shape_of = (lambda blk: _shape_view(nm(blk))) if shapes else (lambda blk: (S.b, S.b))
    S.tiles = {}; S.tile_of = {}; S.tile_cost = {}
    # which (pe, block) inputs may arrive as fabric streams: received once, used by exactly one op (stream_fuse rule)
    import sys as _s, os as _o; _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "compiler")); import stream_fuse
    single = stream_fuse.single_use_receives(S) if stream_fuse.ENABLED else set()
    for st in S.steps:
        for pe, ops in st.ops.items():
            for name, flops, ins, outs in ops:
                if name not in names: continue
                blks = list(outs) + [x for x in ins if x not in outs]
                shapes_ = tuple(shape_of(x) for x in blks)
                can = tilegen.streamable(name, list(shapes_))
                K0 = tilegen.instance(name, list(shapes_))
                strm = frozenset(arr for arr, x in zip(K0.args(), blks) if arr in can and x not in outs and (pe, x) in single)
                key = (name, shapes_, strm)
                if key not in S.tile_of:
                    K = tilegen.instance(name, list(shapes_), streams=sorted(strm) if can else None); S.tiles[K.name] = K; S.tile_of[key] = K.name
                    S.tile_cost[K.name] = tilegen.cost(K)["cycles"]
                S.tile_of[(name, shapes_, pe, tuple(blks))] = S.tile_of[key]        # per-op lookup (the stream subset is per op)
    def tile_key(name, pe, ins, outs):
        blks = list(outs) + [x for x in ins if x not in outs]
        k = (name, tuple(shape_of(x) for x in blks), pe, tuple(blks))
        return k if k in S.tile_of else None
    def op_cycles(name, ins, outs, pe=None):
        blks = list(outs) + [x for x in ins if x not in outs]
        shapes_ = tuple(shape_of(x) for x in blks)
        k = (name, shapes_, pe, tuple(blks)) if pe is not None else None
        if k in S.tile_of: return S.tile_cost[S.tile_of[k]]
        cands = [v for kk, v in S.tile_of.items() if len(kk) == 3 and kk[0] == name and kk[1] == shapes_]
        return S.tile_cost[cands[0]] if cands else None
    S.op_cycles = op_cycles; S.shape_of = shape_of; S.tile_key = tile_key
    return S


# per-PE resource estimate of the unrolled (taskproto) carrier BEFORE emission (2026-12-01, the memory decision of the
# search).  Data: every block ever present at a PE (home blocks, received blocks, outputs) keeps its own slot in the
# store (emit_interp.Store never reuses a slot), b*b words each.  Code: the straight-line program grows with the PE's
# transfers and computes; 3.4 statement lines per item + 60 fits the two calibration packages (gemm n=128 cyclic 8x8:
# 128 items -> 507 lines, 17 KB data, link FAILED; chol n=128: 73 items -> 247 lines, 11.8 KB, linked).  The limit is
# the lint's (csl_lint.MEM_BUDGET): data + lines x 56 B <= 44 KB.
LINES_PER_ITEM, LINES_BASE, TEXT_BYTES_PER_LINE, MEM_BUDGET_KB = 3.4, 60, 56, 44


def resource_estimate(S, b: int, words_of=None) -> Dict:
    """{'data_kb', 'lines', 'mem_kb', 'feasible'} for the unrolled carrier of schedule S (per-PE maximum)"""
    present, sends, recvs, ops = {}, {}, {}, {}
    wof = words_of or getattr(S, "block_words", None) or (lambda blk: b * b)
    for blk in S.initial: present.setdefault(S.home(blk), set()).add(blk)
    for st in S.steps:
        for blk, src, axis, dests in st.comms:
            sends[src] = sends.get(src, 0) + 1
            for d in dests: present.setdefault(d, set()).add(blk); recvs[d] = recvs.get(d, 0) + 1
        for pe, o in st.ops.items():
            ops[pe] = ops.get(pe, 0) + len(o)
            for name, fl, ins, outs in o:
                for x in outs: present.setdefault(pe, set()).add(x)
    pes = set(present) | set(ops)
    data = max((sum(wof(blk) for blk in present.get(pe, ())) * 4 for pe in pes), default=0)
    items = max((sends.get(pe, 0) + recvs.get(pe, 0) + ops.get(pe, 0) for pe in pes), default=0)
    lines = int(LINES_PER_ITEM * items + LINES_BASE)
    mem = (data + lines * TEXT_BYTES_PER_LINE) / 1024
    return {"data_kb": round(data / 1024, 1), "lines": lines, "mem_kb": round(mem, 1), "feasible": mem <= MEM_BUDGET_KB}


def comm_volume(S: DF.DFSchedule) -> Tuple[int, int]:
    """(number of multicasts, destination-words) of a schedule"""
    n = 0; words = 0
    for st in S.steps:
        for blk, src, axis, dests in st.comms: n += 1; words += len(dests) * S.words_of(blk)
    return n, words


if __name__ == "__main__":
    import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler"))
    import cost_dag as CD
    DF.LITE = False
    h = w = 8; n = 64; b = 8; nb = n // b
    hand = DF.chol_2d(h, w, n, b)
    gen = schedule(cholesky_dag(nb, b), h, w, DF.cyclic_home(h, w), b, name="chol generic")
    for S in (hand, gen):
        ok, why = S.verify(); nc, words = comm_volume(S)
        print(f"{S.name:35s} verify={ok} steps={len(S.steps):3d} multicasts={nc:4d} dest-words={words:6d} DAG cost={CD.simulate(S, 300, 20, 200):8.0f}")
    for name, g in (("trsm", trsm_dag(nb, nb, b)), ("gemm", gemm_dag(nb, nb, nb, b)), ("lu", lu_dag(nb, b))):
        S = schedule(g, h, w, DF.cyclic_home(h, w), b)
        ok, why = S.verify(); nc, words = comm_volume(S)
        print(f"{S.name:35s} verify={ok} steps={len(S.steps):3d} multicasts={nc:4d} dest-words={words:6d} DAG cost={CD.simulate(S, 300, 20, 200):8.0f}  ops={len(g.ops)}")
