"""
parametric.py -- lowering of a blockprog.Program to the ROLE-PROGRAM form, host side + python executor (2026-11-25).

The PE program that this prepares (and that emit_parametric will print as CSL) is

    for l in 0 .. L-1:                                  # levels, closed form (blockprog.fit_levels)
        for each sub-step of level l (queue budget):
            bind my input queues to the colors arriving now; post the receives (landing slots) / drains
            post my sends: own blocks (offset by the strided layout formula) or a slot I am anchor for
            wait
        for each statement s:                           # my ops at level l, by the strided owner loops
            for (vars) in owned instances of s at level l:
                tile kernel (s.name) on (outs + ins), inputs either owned (formula) or in a landing slot

Everything that varies per level but is NOT computable cheaply on the PE is a small per-level DESCRIPTOR table
per PE (receives, sends, drains with their colors and slots): O(levels) words, host-written with the initial
store.  The ops themselves are never tabulated: the loops over owned blocks are code (that is what keeps the
program O(1) in n).  Colors are the static per-source-position flooding colors of the multicast lowering
(row-src{x}: w colors, col-src{y}: h colors; h + w <= 21).

    lower(P, nb, h, w, kind, b)  -> PProgram (per-PE descriptors + layout)
    execute(pp, mats)            -> final owned blocks per PE   (the python mirror of the CSL program)
    python compiler/parametric.py   checks execute() == make_initial_store.run_numpy(unrolled schedule) for
                                    chol / lu / trsm / gemm, several nb and grids, and prints descriptor sizes
"""
import os as _os, sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Optional
import numpy as np
import blockprog as BP, blockdag as BD, dataflow as DF, tilegen

MAX_Q = 6                      # input queues a PE can have bound at once (emit_interp.MAX_Q)
MAX_ASYNC = 6                  # microthreads: receives (kept or drained) + sends outstanding per PE per sub-step
# batch-2b CS-3 (2026-11-28): the gemm tearing is a +4-word misplacement in the receive landing layer that appears only
# when a PE receives on its row and its column at the same time (1x8 row-only: 0 torn words; 2x2 and 8x8: torn).
# STAGGER_AXES keeps every sub-step on ONE axis (row messages first, then column messages), so a PE never has row and
# column receives in flight together; cost = one more sub-step (one more wait) per level for SUMMA-shaped levels.
STAGGER_AXES = False


@dataclass
class SubStep:
    """one sub-step of a level on one PE.
    recvs: (color, unit, nblk, keep, q)   a MESSAGE landing at slot unit `unit` (nblk block units; drains land in the
                                          scratch run), on input queue q
    sends: (color, [(kind, block, unit)]) one message: the blocks a PE sends on that colour this level, in order
                                          (kind "own": the block's home copy; "slot": a landing unit it forwards)
    pre_mask: completion bits of drains posted in EARLIER sub-steps on queues this sub-step rebinds (waited first)
    wait_mask: bits to wait for at the end: kept receives + sends (drains are waited lazily through pre_mask)"""
    recvs: List[Tuple[str, int, int, bool, int]] = field(default_factory=list)
    sends: List[Tuple[str, List[Tuple[str, Tuple, int]]]] = field(default_factory=list)
    pre_mask: int = 0
    wait_mask: int = 0


@dataclass
class Level:
    subs: List[SubStep] = field(default_factory=list)
    ops: List[Tuple[str, List[Tuple], List[Tuple]]] = field(default_factory=list)    # (name, ins, outs) -- for the executor; the PE recomputes them
    slot_of: Dict[Tuple, int] = field(default_factory=dict)                            # block -> slot unit (kept messages)


@dataclass
class PProgram:
    P: BP.Program; nb: int; h: int; w: int; kind: str; b: int
    place: BP.Placement
    levels: Dict[Tuple[int, int], List[Level]]
    slots: int                                     # landing slot units per level half
    max_msg: int                                   # longest message in blocks (scratch run / send buffer size)
    owned: Dict[Tuple[int, int], Dict[str, List[Tuple]]]   # pe -> matrix -> owned blocks (layout order)

    def descriptor_words(self, pe) -> int:
        n = 0
        for L in self.levels[pe]:
            n += 1 + 4 * len(L.slot_of) + 1
            for s in L.subs: n += 3 + 4 * len(s.recvs) + sum(2 + 4 * len(blks) for _, blks in s.sends)
        return n


def _color(axis, src): return f"row-src{src[1]}" if axis == "row" else f"col-src{src[0]}"
QBASE = 2
def qbit(q): return 1 << (q - QBASE)            # input queue q -> completion bit (emit_interp convention)
OUT_BIT = {"row": 1 << MAX_Q, "col": 1 << (MAX_Q + 1)}


def slot_lifetime_check(pp: "PProgram", prefetch: bool = True):
    """Static check of the landing-slot discipline (the race family the 2026-11-27 gemm dump analysis suspected):
    a receive posted into slot unit S must not overlap any read of S (an op of the level, or a 'slot' send) that
    can execute before the wait covering that receive.  Reads: ops of level l read parity-l units after all sub-step
    waits of l; 'slot' sends of sub-step s read units received in earlier sub-steps of l (waited).  Writes: kept
    receives of sub-step s land in parity-l units allocated monotonically within the level; with prefetch the first
    sub-step of level l+1 (parity l+1) is posted before the ops of level l.  Returns (ok, problems).  Drains land
    in the scratch run, which nothing reads."""
    problems = []
    for pe, levels in pp.levels.items():
        for li, L in enumerate(levels):
            par = li % 2
            landed = set()                                   # units already waited for in this level
            for si, sub in enumerate(L.subs):
                writes = {(r[1] + t) for r in sub.recvs if r[3] for t in range(r[2])}
                reads = {u for _, items in sub.sends for kind, bk, u in items if kind == "slot"}
                if reads - landed: problems.append(f"PE {pe} level {li} sub {si}: slot send reads units {sorted(reads - landed)} not yet waited")
                if writes & reads: problems.append(f"PE {pe} level {li} sub {si}: receive lands in units {sorted(writes & reads)} read by a send of the same sub-step")
                if writes & landed: problems.append(f"PE {pe} level {li} sub {si}: receive re-lands in units {sorted(writes & landed)} already holding this level's blocks")
                landed |= writes
            # ops of the level read only this level's slots (slot_of) -> parity-l; the prefetched receives of
            # level li+1 go to parity (li+1): disjoint by construction, checked here against the unit sets
            if prefetch and li + 1 < len(levels) and levels[li + 1].subs:
                nxt = {(r[1] + t) for r in levels[li + 1].subs[0].recvs if r[3] for t in range(r[2])}
                if nxt & set(L.slot_of.values()) and par == (li + 1) % 2:
                    problems.append(f"PE {pe} level {li}: prefetched receives of level {li + 1} overlap this level's slots")
    return not problems, problems


def lower(P: BP.Program, nb: int, h: int, w: int, kind: str, b: int = 8) -> PProgram:
    place = BP.Placement(kind, h, w, nb, layers=getattr(P, "layers", {}))
    if any(s.level is None for s in P.stmts): P.fit_levels()
    L = P.max_level(nb) + 1
    levels = {(y, x): [] for y in range(h) for x in range(w)}
    max_units = 0; max_msg = 1
    drain_on_q = {pe: {} for pe in levels}          # pe -> queue -> True while a drain posted on it has not been waited
    for l in range(L):
        views = {pe: BP.pe_view(P, nb, place, pe, l) for pe in levels}
        # ---- messages: one per (source PE, axis) per level: all blocks that PE sends on that colour, with the
        #      union of their destinations.  Row messages first (anchors forward what they received in the row phase).
        msgs = []
        for pe, (ops, sends, recvs) in views.items():
            for axis in ("row", "col"):
                blks = [(bk, dests) for bk, ax, dests in sends if ax == axis]
                if blks: msgs.append((pe, axis, [bk for bk, _ in blks], set().union(*[set(d) for _, d in blks])))
        # column messages that only carry the sender's OWN blocks do not depend on the row phase: pack them with it
        if STAGGER_AXES:
            rowm = [m for m in msgs if m[1] == "row"]
        else:
            rowm = [m for m in msgs if m[1] == "row" or all(place(bk) == m[0] for bk in m[2])]
        colm = [m for m in msgs if m not in rowm]
        def line_of(src, axis): return [(src[0], x) for x in range(w)] if axis == "row" else [(y, src[1]) for y in range(h)]
        def pack(ms):
            groups: List[List] = []
            for m in ms:
                src, axis, blks, dests = m; line = line_of(src, axis)
                for g in groups:
                    if any(s2 == src and ax2 == axis for s2, ax2, _, _ in g): continue          # one message per colour per level anyway
                    load = {}
                    for s2, ax2, _, _ in g:
                        load[s2] = load.get(s2, 0) + 1
                        for p_ in line_of(s2, ax2):
                            if p_ != s2: load[p_] = load.get(p_, 0) + 1
                    if all(load.get(p_, 0) + 1 <= MAX_ASYNC for p_ in line):
                        g.append(m); break
                else: groups.append([m])
            return groups
        groups = pack(rowm) + pack(colm)
        unit_of: Dict[Tuple[Tuple[int, int], Tuple], int] = {}      # (pe, block) -> slot unit on that pe
        next_unit = {pe: 0 for pe in levels}
        per_pe = {pe: [] for pe in levels}
        for g in groups:
            subs = {pe: SubStep() for pe in levels}
            for src, axis, blks, dests in g:
                max_msg = max(max_msg, len(blks))
                items = []
                for bk in blks:
                    if (src, bk) in unit_of: items.append(("slot", bk, unit_of[(src, bk)]))
                    else: items.append(("own", bk, -1))
                subs[src].sends.append((_color(axis, src), items))
                for d in line_of(src, axis):
                    if d == src: continue
                    keep = d in dests
                    if keep:
                        u = next_unit[d]; next_unit[d] += len(blks)
                        for t, bk in enumerate(blks): unit_of[(d, bk)] = u + t
                        subs[d].recvs.append((_color(axis, src), u, len(blks), True, -1))
                    else:
                        subs[d].recvs.append((_color(axis, src), -1, len(blks), False, -1))
            # queues: kept receives on the low queues, drains on the high ones; a drain's queue is rebound later
            # only after its completion is waited (pre_mask of that later sub-step)
            for pe in levels:
                sub = subs[pe]; kept = [r for r in sub.recvs if r[3]]; drains = [r for r in sub.recvs if not r[3]]
                assert len(sub.recvs) <= MAX_Q, (l, pe, len(sub.recvs))
                qs = list(range(QBASE, QBASE + MAX_Q)); pre = 0; recs = []
                for i_, r in enumerate(kept + drains):
                    q = qs[i_] if r[3] else qs[MAX_Q - 1 - (i_ - len(kept))]
                    if drain_on_q[pe].pop(q, False): pre |= qbit(q)
                    recs.append((r[0], r[1], r[2], r[3], q))
                    if not r[3]: drain_on_q[pe][q] = True
                sub.recvs = recs; sub.pre_mask = pre
                sub.wait_mask = sum(qbit(r[4]) for r in recs if r[3]) | sum(OUT_BIT["row" if c.startswith("row") else "col"] for c, _ in sub.sends)
                per_pe[pe].append(sub)
        max_units = max(max_units, max(next_unit.values()))
        for pe in levels:
            ops, _, _ = views[pe]
            lv = Level(per_pe[pe], [(s.name, [BP._blk(e, env) for e in s.ins], [BP._blk(e, env) for e in s.outs]) for s, env in ops])
            lv.slot_of = {bk: u for (p_, bk), u in unit_of.items() if p_ == pe}
            levels[pe].append(lv)
    g = P.instantiate(nb, b)
    names = sorted({x[0] for d in P.inputs for x in [d.blk]} | {x[0] for s in P.stmts for x in s.outs})
    owned = {pe: {} for pe in levels}
    for nm in names:
        for i in range(nb):
            for j in range(nb):
                owned[place((nm, i, j))].setdefault(nm, []).append((nm, i, j))
    return PProgram(P, nb, h, w, kind, b, place, levels, max_units, max_msg, owned)


def execute(pp: PProgram, mats: Dict[str, "callable"]) -> Dict[Tuple, np.ndarray]:
    """run the role program level by level in numpy (the mirror of the CSL program); returns block -> final value
    for every block that exists on its home PE"""
    b = pp.b; bb = b * b
    val: Dict[Tuple[int, int], Dict[Tuple, np.ndarray]] = {pe: {} for pe in pp.levels}
    slots: Dict[Tuple[int, int], np.ndarray] = {pe: np.zeros((max(1, pp.slots) + pp.max_msg) * bb, np.float32) for pe in pp.levels}
    g = pp.P.instantiate(pp.nb, b)
    for bk in g.inputs: val[pp.place(bk)][bk] = np.asarray(mats[bk[0]](bk[1], bk[2]), np.float32).copy()
    L = len(next(iter(pp.levels.values())))
    for l in range(L):
        nsub = max(len(pp.levels[pe][l].subs) for pe in pp.levels)
        for k in range(nsub):
            inflight = {}
            for pe in pp.levels:
                subs = pp.levels[pe][l].subs
                if k >= len(subs): continue
                for color, items in subs[k].sends:
                    parts = []
                    for kind_, bk, u in items:
                        parts.append(val[pe][bk].ravel() if kind_ == "own" else slots[pe][u * bb:(u + 1) * bb])
                    inflight[(color, pe[0] if color.startswith("row") else pe[1])] = np.concatenate(parts)
            for pe in pp.levels:
                subs = pp.levels[pe][l].subs
                if k >= len(subs): continue
                for color, u, nblk, keep, q in subs[k].recvs:
                    key = (color, pe[0] if color.startswith("row") else pe[1])
                    assert key in inflight, f"level {l}: {pe} expects colour {color} but nothing was sent"
                    if keep: slots[pe][u * bb:(u + nblk) * bb] = inflight[key]
        for pe in pp.levels:
            lv = pp.levels[pe][l]
            for name, ins, outs in lv.ops:
                blks = list(outs) + [x for x in ins if x not in outs]
                arrays = {}
                K = tilegen.instance(name, [(b, b)] * len(blks))
                for arr, bk in zip(K.args(), blks):
                    if pp.place(bk) == pe:
                        if bk not in val[pe]: val[pe][bk] = np.zeros((b, b), np.float32)
                        arrays[arr] = val[pe][bk]
                    else:
                        u = lv.slot_of[bk]; arrays[arr] = slots[pe][u * bb:(u + 1) * bb].reshape(b, b)
                tilegen.interpret(K, arrays)
                for arr, bk in zip(K.args(), blks):
                    if pp.place(bk) != pe: slots[pe][lv.slot_of[bk] * bb:(lv.slot_of[bk] + 1) * bb] = arrays[arr].ravel()
    out = {}
    for pe, d in val.items(): out.update(d)
    return out


def _mats(alg, n, b, rng):
    blk = lambda M: (lambda i, j: M[i*b:(i+1)*b, j*b:(j+1)*b])
    if alg == "chol":
        G = rng.standard_normal((n, n)).astype(np.float32); A = (G @ G.T + n * np.eye(n)).astype(np.float32); return {"A": blk(A)}
    if alg == "lu":
        A = (rng.standard_normal((n, n)) + n * np.eye(n)).astype(np.float32); return {"A": blk(A)}
    if alg == "trsm":
        Lm = (np.tril(rng.standard_normal((n, n))) + n * np.eye(n)).astype(np.float32); B = rng.standard_normal((n, n)).astype(np.float32); return {"L": blk(Lm), "B": blk(B)}
    A = rng.standard_normal((n, n)).astype(np.float32); B = rng.standard_normal((n, n)).astype(np.float32)
    return {"A": blk(A), "B": blk(B), "C": lambda i, j: np.zeros((b, b), np.float32)}


_mats_plain = _mats
def _mats(alg, n, b, rng):
    m = _mats_plain(alg, n, b, rng); m["P"] = lambda i, j: np.zeros((b, b), np.float32)      # 2.5D partials start at zero
    return m


if __name__ == "__main__":
    import make_initial_store as MIS
    bad = 0
    for alg in ("chol", "lu", "trsm", "gemm"):
        P = BP.PROGRAMS[alg](); P.fit_levels()
        for nb, (h, w), kind in ((6, (4, 4), "cyclic"), (8, (4, 4), "blocked"), (8, (8, 8), "cyclic"), (16, (8, 8), "cyclic"), (16, (4, 4), "blocked")):
            b = 8; n = nb * b; rng = np.random.default_rng(0); mats = _mats(alg, n, b, rng)
            pp = lower(P, nb, h, w, kind, b)
            got = execute(pp, mats)
            S = BD.schedule(BP.DAGS[alg](nb, b), h, w, pp.place.home, b)
            BD.tiles_for(S, {"chol": ["chol", "trsmrt", "gemm", "syrk"], "lu": ["lu", "trsm_lu", "trsm_ru", "gemm_sub"], "trsm": ["trsm", "gemm_sub"], "gemm": ["gemm_add"]}[alg], b)
            ref = MIS.run_numpy(S, mats)
            err = max(float(np.abs(got[bk] - ref[bk]).max()) for bk in ref if bk in got)
            missing = [bk for bk in ref if bk not in got]
            words = max(pp.descriptor_words(pe) for pe in pp.levels); subs = max(sum(len(L.subs) for L in pp.levels[pe]) for pe in pp.levels)
            flag = "" if err < 1e-4 and not missing else "   <-- MISMATCH"; bad += bool(flag)
            print(f"{alg:5s} nb={nb:2d} {h}x{w} {kind:7s}: role program vs unrolled numpy max diff {err:.1e}, missing {len(missing)}; levels {len(pp.levels[(0,0)])}, sub-steps/PE {subs}, slot units {pp.slots}, max msg {pp.max_msg} blocks, descriptor <= {words} words/PE{flag}")
    sys.exit(1 if bad else 0)
