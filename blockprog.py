"""
blockprog.py -- block equations as a LOOP PROGRAM, and the PARAMETRIC schedule derived from it (2026-11-25).

Why: blockdag.schedule() unrolls everything (one DFSchedule step list, one straight-line program per PE class):
at n=128 on 8x8 that is 64 PE classes and 33k lines of CSL, growing with n^2.  The official hand-written kernels
are ONE program with runtime role branches (px, py, k).  To emit that form the compiler needs the schedule in
closed form: which ops a PE runs at step k and which blocks it sends / receives, as functions of (px, py, k).

The front end here is the same block equations as blockdag.cholesky_dag & co., but with the loops kept symbolic:

    P = Program("chol", inputs=[Dom(("A", "i", "j"), [("i", 0, "nb"), ("j", 0, "i+1")])])
    P.loop("k", 0, "nb", [
        Stmt("chol",   ins=[("A","k","k")],                    outs=[("L","k","k")], flops="b3/3"),
        Loop("i", "k+1", "nb", [Stmt("trsmrt", [("L","k","k"), ("A","i","k")], [("L","i","k")], "b3")]),
        Loop("i", "k+1", "nb", [Loop("j", "k+1", "i", [Stmt("gemm", ...)]), Stmt("syrk", ... j := i ...)]),
    ])

    P.instantiate(nb, b)            -> blockdag.BlockDAG   (bit-for-bit the hand-written DAG: checked in the test)
    P.fit_levels()                  -> level(stmt instance) = a . vars + c, fitted on small nb and verified EXACTLY
    P.expand(nb, h, w, place)       -> dataflow.DFSchedule produced by the PARAMETRIC procedure (per level: solve the
                                       level equation for the step variable, enumerate the other loop variables over
                                       their domain, owner computes, row/col/anchor communication) -- the same
                                       procedure the PE program will run with (px, py) fixed.
The test (python blockprog.py) checks expand() == blockdag.schedule() step by step for chol / lu / trsm / gemm on
several nb, grids and both placements.  That equality is what licenses emitting the parametric program.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Callable, Optional, Union
import itertools
import numpy as np
from tilegen import Aff
import blockdag as BD
import dataflow as DF

Block = Tuple
PE = Tuple[int, int]


def E(x) -> Aff: return Aff.parse(x)


@dataclass
class Stmt:
    name: str
    ins: List[Tuple]                 # ("A", expr, expr) with expr an affine string in loop vars / nb
    outs: List[Tuple]
    flops: str                       # "b3", "b3/3", "2*b3"
    idx: int = -1
    loops: List["Loop"] = field(default_factory=list)      # enclosing loops (outermost first), filled by Program
    level: Optional[Tuple[Dict[str, float], float]] = None  # (coeff per loop var, const)

    def flops_of(self, b): return eval(self.flops.replace("b3", "(b**3)"), {}, {"b": b})
    def vars(self): return [L.var for L in self.loops]


@dataclass
class Loop:
    var: str; lo: str; hi: str; body: List[Union["Loop", Stmt]]


@dataclass
class Dom:
    """an input block family: block expr over a loop nest"""
    blk: Tuple; loops: List[Tuple[str, str, str]]


def _blk(expr: Tuple, env: Dict[str, int]) -> Block:
    return (expr[0],) + tuple(int(E(e).subst(env)) for e in expr[1:])


class Program:
    def __init__(self, name: str, inputs: List[Dom]):
        self.name = name; self.inputs = inputs; self.body: List[Union[Loop, Stmt]] = []; self.stmts: List[Stmt] = []

    def loop(self, var, lo, hi, body): self.body.append(Loop(var, lo, hi, body)); self._index(); return self
    def add(self, node): self.body.append(node); self._index(); return self

    def _index(self):
        self.stmts = []
        def rec(nodes, loops):
            for n in nodes:
                if isinstance(n, Loop): rec(n.body, loops + [n])
                else: n.idx = len(self.stmts); n.loops = list(loops); self.stmts.append(n)
        rec(self.body, [])

    # ------------------------------------------------------------------ concrete DAG (the unrolled front end)
    def instantiate(self, nb: int, b: int) -> BD.BlockDAG:
        g = BD.BlockDAG(self.name); env0 = {"nb": nb, "nb_c": self.nb_c(nb)}
        for d in self.inputs:
            for env in self._enum(d.loops, env0): g.input(_blk(d.blk, env))
        def rec(nodes, env):
            for n in nodes:
                if isinstance(n, Loop):
                    for v in range(int(E(n.lo).subst(env)), int(E(n.hi).subst(env))): rec(n.body, {**env, n.var: v})
                else: g.op(n.name, [_blk(x, env) for x in n.ins], [_blk(x, env) for x in n.outs], n.flops_of(b))
        rec(self.body, env0)
        return g

    @staticmethod
    def _enum(loops, env):
        if not loops: yield dict(env); return
        var, lo, hi = loops[0]
        for v in range(int(E(lo).subst(env)), int(E(hi).subst(env))):
            yield from Program._enum(loops[1:], {**env, var: v})

    def instances(self, s: Stmt, env0):
        """all (env) of a statement's loop nest under env0 (nb and any already-bound variables)"""
        loops = [(L.var, L.lo, L.hi) for L in s.loops]
        yield from self._enum(loops, env0)

    # ------------------------------------------------------------------ level fit
    def fit_levels(self, nbs=(4, 5, 6), b=1):
        """level(instance) = sum a_v * v + c, fitted per statement by least squares over the concrete DAGs and then
        verified exactly on every instance (raises if the levels are not affine in the loop variables)"""
        rows: Dict[int, List[Tuple[List[int], int]]] = {s.idx: [] for s in self.stmts}
        for nb in nbs:
            g = self.instantiate(nb, b); lv = g.levels(); env0 = {"nb": nb, "nb_c": self.nb_c(nb)}
            # walk in the same order as instantiate to pair ops with statement envs
            it = iter(range(len(g.ops)))
            def rec(nodes, env):
                for n in nodes:
                    if isinstance(n, Loop):
                        for v in range(int(E(n.lo).subst(env)), int(E(n.hi).subst(env))): rec(n.body, {**env, n.var: v})
                    else:
                        oi = next(it); rows[n.idx].append(([env[v] for v in n.vars()], lv[oi]))
            rec(self.body, env0)
        self.steady = False
        pending = []
        for s in self.stmts:
            X = np.array([x + [1] for x, _ in rows[s.idx]], float); y = np.array([l for _, l in rows[s.idx]], float)
            if len(X) == 0: s.level = ({v: 0.0 for v in s.vars()}, 0.0); continue
            coef, *_ = np.linalg.lstsq(X, y, rcond=None); coef = np.round(coef)
            if np.allclose(X @ coef, y):
                s.level = ({v: float(c) for v, c in zip(s.vars(), coef[:-1])}, float(coef[-1]))
            else: pending.append((s, X, y))
        if pending:
            # Not affine everywhere: layered programs fold partials whose last update time varies with the layer, so
            # the ASAP level of a fold is periodic, not affine.  The parametric schedule needs a formula: use the
            # program's PERIOD (the slopes of the exactly-fitted statements per loop variable) and the smallest
            # intercept that keeps the formula >= ASAP for every instance.  Instances then run no earlier than ASAP
            # with every producer on the same formulas; expand() is validated by DFSchedule.verify + numpy.
            slopes: Dict[str, float] = {}
            for s in self.stmts:
                if s.level is None: continue
                for v, a in s.level[0].items():
                    if a != 0: slopes[v] = max(slopes.get(v, 0.0), a)
            for s, X, y in pending:
                sl = np.array([slopes.get(v, 0.0) for v in s.vars()])
                if not sl.any(): raise ValueError(f"{self.name}: levels of `{s.name}` are not affine in {s.vars()} and no period is known")
                c0 = float(np.max(y - X[:, :-1] @ sl))
                s.level = ({v: float(a) for v, a in zip(s.vars(), sl)}, c0)
            self.steady = True
        return {s.name + str(s.idx): s.level for s in self.stmts}

    def level_of(self, s: Stmt, env) -> int:
        a, c = s.level; return int(sum(a[v] * env[v] for v in a) + c)

    def max_level(self, nb: int) -> int:
        m = -1
        for s in self.stmts:
            for env in self.instances(s, {"nb": nb, "nb_c": self.nb_c(nb)}): m = max(m, self.level_of(s, env))
        return m

    # ------------------------------------------------------------------ parametric enumeration
    def instances_at_level(self, s: Stmt, l: int, nb: int):
        """the instances of s at level l, found the way the PE program will: solve the level equation for the loop
        variable(s) it depends on (level_pin), enumerate the others over their (possibly dependent) bounds"""
        pin = level_pin(self, s, l)
        if pin is None: return
        loops = [(L.var, L.lo, L.hi) for L in s.loops]
        def rec(ls, env):
            if not ls: yield dict(env); return
            var, lo, hi = ls[0]
            if var in pin:
                if int(E(lo).subst(env)) <= pin[var] < int(E(hi).subst(env)): yield from rec(ls[1:], {**env, var: pin[var]})
                return
            for x in range(int(E(lo).subst(env)), int(E(hi).subst(env))): yield from rec(ls[1:], {**env, var: x})
        yield from rec(loops, {"nb": nb, "nb_c": self.nb_c(nb)})

    def nb_c(self, nb):
        return nb // self.c if getattr(self, "c", 1) > 1 else nb

    def expand(self, nb: int, h: int, w: int, place: Callable[[Block], PE], b: int = 1, name: str = "") -> DF.DFSchedule:
        """DFSchedule by the parametric procedure (mirrors blockdag.schedule's communication rule exactly)"""
        if any(s.level is None for s in self.stmts): self.fit_levels()
        home = place; steps: List[DF.Step] = []; required = set()
        g = self.instantiate(nb, b); final = g.final_blocks()
        writes: Dict[Block, int] = {}
        for o in g.ops:
            for bk in o.outs: writes[bk] = writes.get(bk, 0) + 1
        inputs = set(g.inputs)
        for l in range(self.max_level(nb) + 1):
            ops = []
            for s in self.stmts:
                for env in self.instances_at_level(s, l, nb):
                    ops.append((s, env, [_blk(x, env) for x in s.ins], [_blk(x, env) for x in s.outs]))
            need: Dict[Block, Set[PE]] = {}
            for s, env, ins, outs in ops:
                pe = home(outs[0])
                for bk in ins:
                    if home(bk) != pe: need.setdefault(bk, set()).add(pe)
            sA, sB = DF.Step(), DF.Step()
            for bk, dests in need.items():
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
                    anchor = (src[0], c); sB.comms.append((bk, anchor, "col", sorted(set(ds) - {anchor})))
            for s, env, ins, outs in ops:
                pe = home(outs[0]); sB.op(pe, s.name, s.flops_of(b), ins, outs)
                for bk in outs:
                    if bk in final and writes[bk] == 1: required.add((pe, s.name, bk))     # same rule as blockdag.schedule
            if sA.comms: steps.append(sA)
            steps.append(sB)
        return DF.DFSchedule(h, w, b, home, inputs, steps, required, name=name or f"{self.name} parametric {h}x{w}")


# ----------------------------------------------------------------------------------------- the PE view
class Placement:
    """a placement rule the PE program can INVERT: given a block index expression and my coordinate, which values
    of the loop variable put the block on me.  cyclic: row index == py (mod h); blocked: row index in my patch.
    layered: a matrix name in `layers` (2.5D partials) encodes the layer in its COLUMN index, col = c*j + l, and
    lives at the home of (i, j) shifted by l*(dh, dw) on the torus."""
    def __init__(self, kind: str, h: int, w: int, nb: int, layers: Dict[str, Tuple[int, int, int]] = None):
        self.kind, self.h, self.w, self.nb = kind, h, w, nb
        self.rh, self.rw = max(1, nb // h), max(1, nb // w)
        assert kind in ("cyclic", "blocked"), f"the PE-side inverse supports cyclic/blocked only (got {kind}); mirror/bc placements run through the unrolled path (wc.py gen dag)"
        self.base = DF.placement(kind, h, w, nb)
        self.layers = layers or {}                     # name -> (c, dh, dw)
    def home(self, blk):
        nm = blk[0]
        if nm in self.layers:
            c, dh, dw = self.layers[nm]; j, l = blk[2] // c, blk[2] % c
            y, x = self.base(("A", blk[1], j)); return ((y + l * dh) % self.h, (x + l * dw) % self.w)
        return self.base(blk)
    def __call__(self, blk): return self.home(blk)
    def values(self, e: Aff, var: str, env, lo: int, hi: int, coord: int, axis: int, name: str = None):
        """values v in [lo, hi) with  home(e[var := v])[axis] == coord.  Plain names: e = var + const or constant.
        Layered names: row expr = var + const; col expr = c*var + l (l already bound), the stride is c."""
        c0 = e.without(var).subst(env); a = e.coeff(var)
        shift = 0; stride = 1
        if name in self.layers:
            c, dh, dw = self.layers[name]
            if axis == 1:
                l = int(c0) % c; shift = l * dw; c0 = int(c0) // c; stride = c
                assert a in (0, c), f"layered column expression {e} must be {c}*var + l"
                a = a // c
            else:
                # the layer is not visible in the row expression: it is bound through the column index of the same
                # block, which the caller passes as `coord` already un-shifted (see enum_at_level)
                shift = 0
        if a == 0:
            idx = int(c0); ok = ((idx + shift) % (self.h if axis == 0 else self.w) == coord) if self.kind == "cyclic" else ((idx // (self.rh if axis == 0 else self.rw) + shift) % (self.h if axis == 0 else self.w) == coord)
            return range(lo, hi) if ok else range(0)
        assert a == 1, f"index expression {e} is not var + const"
        if self.kind == "cyclic":
            m = self.h if axis == 0 else self.w
            start = lo + ((coord - shift - int(c0) - lo) % m)
            return range(start, hi, m)
        r = self.rh if axis == 0 else self.rw
        t = (coord - shift) % (self.h if axis == 0 else self.w)
        return range(max(lo, t * r - int(c0)), min(hi, (t + 1) * r - int(c0)))


def level_pin(P: Program, s: Stmt, l: int):
    """solve the level equation of statement s for level l.  One dependent variable v: v = (l - c0) / a_v.  Two
    dependent variables (u, v) with a_u = m * a_v and v in [0, m) (the layered k = m*u + v form): t = (l - c0) / a_v,
    u = t // m, v = t % m.  Returns {var: value} or None when no instance is at this level."""
    a, c0 = s.level; dep = [v for v in s.vars() if a[v] != 0]
    if not dep: return {} if int(c0) == l else None
    if len(dep) == 1:
        t = (l - c0) / a[dep[0]]
        return {dep[0]: int(t)} if t == int(t) else None
    if len(dep) == 2:
        u, v = dep if abs(a[dep[0]]) >= abs(a[dep[1]]) else (dep[1], dep[0])
        Lv = next(L for L in s.loops if L.var == v); m = int(E(Lv.hi).k) if E(Lv.hi).is_const() and int(E(Lv.lo).k) == 0 else None
        if m is None or a[u] != m * a[v]: raise ValueError(f"{P.name}: `{s.name}` level depends on {dep} but not in the m*u + v form")
        t = (l - c0) / a[v]
        if t != int(t): return None
        t = int(t); return {u: t // m, v: t % m}
    raise ValueError(f"{P.name}: `{s.name}` level depends on {dep}; the PE program solves for at most two variables")


def enum_at_level(P: Program, s: Stmt, l: int, nb: int, place: Placement, blk_expr: Optional[Tuple] = None, pe: Optional[PE] = None, row_only=False):
    """instances of s at level l whose block `blk_expr` lives on `pe` (or on pe's row when row_only): the loop
    variables pinned by the level equation or restricted by the placement inverse, the rest enumerated.
    This is the loop nest the PE program runs."""
    pin = level_pin(P, s, l)
    if pin is None: return
    loops = [(L.var, L.lo, L.hi) for L in s.loops]
    layered = blk_expr is not None and blk_expr[0] in place.layers
    def rec(ls, env):
        if not ls: yield dict(env); return
        var, lo, hi = ls[0]; lo_, hi_ = int(E(lo).subst(env)), int(E(hi).subst(env))
        if var in pin:
            vals = [pin[var]] if lo_ <= pin[var] < hi_ else []
        else:
            vals = range(lo_, hi_)
            if blk_expr is not None:
                er, ec = E(blk_expr[1]), E(blk_expr[2])
                if er.coeff(var) != 0:
                    coord = pe[0]
                    if layered:
                        # the row coordinate is shifted by the layer l = col % c; the unbound column variable j
                        # contributes c*j (0 mod c), so l is read off the bound part of the column expression
                        c_, dh, dw = place.layers[blk_expr[0]]
                        bound = ec
                        for v in list(ec.c):
                            if v not in env: bound = bound.without(v)
                        lcol = int(bound.subst(env)) % c_
                        coord = (pe[0] - lcol * dh) % place.h
                    vals = place.values(er, var, env, lo_, hi_, coord, 0, blk_expr[0])
                elif ec.coeff(var) != 0 and not row_only: vals = place.values(ec, var, env, lo_, hi_, pe[1], 1, blk_expr[0])
        for x in vals:
            env2 = {**env, var: x}
            yield from rec(ls[1:], env2)
    for env in rec(loops, {"nb": nb, "nb_c": P.nb_c(nb)}):
        if blk_expr is not None:                       # constant indices / dependent bounds: final check
            hm = place(_blk(blk_expr, env))
            if (hm[0] != pe[0]) or (not row_only and hm[1] != pe[1]): continue
        yield env


def pe_view(P: Program, nb: int, place: Placement, pe: PE, l: int):
    """what PE `pe` does at level l, computed from (px, py, l) alone:
        ops      : [(stmt, env)]
        sends    : [(blk, axis, dests)]   multicasts this PE originates (as holder or as anchor)
        recvs    : [(blk, src, axis)]     blocks that arrive for this PE's ops
    Mirrors blockdag.schedule's row/col/anchor rule; the test checks the union over PEs equals expand()."""
    ops = [(s, env) for s in P.stmts for env in enum_at_level(P, s, l, nb, place, s.outs[0], pe)]
    def dests_of(bk):                                  # all consumers of block bk at level l (anyone can compute it)
        src = place(bk); out = set()
        for s2 in P.stmts:
            for q, ie in enumerate(s2.ins):
                if ie[0] != bk[0]: continue
                for env in enum_at_level(P, s2, l, nb, place, ie, src):
                    if _blk(ie, env) == bk:
                        d = place(_blk(s2.outs[0], env))
                        if d != src: out.add(d)
        return out
    def plan(bk):
        src = place(bk); dests = dests_of(bk)
        rows = sorted(d for d in dests if d[0] == src[0] and d != src)
        cols = sorted(d for d in dests if d[1] == src[1] and d != src)
        rest = sorted(d for d in dests if d[0] != src[0] and d[1] != src[1])
        anchors: Dict[int, List[PE]] = {}
        for d in rest: anchors.setdefault(d[1], []).append(d)
        row_dests = sorted(set(rows) | {(src[0], c) for c in anchors})
        return src, row_dests, cols, anchors
    sends = []; seen = set()
    # blocks I hold that others need: the inputs of consumer instances whose block is on me
    for s2 in P.stmts:
        for ie in s2.ins:
            for env in enum_at_level(P, s2, l, nb, place, ie, pe):
                bk = _blk(ie, env)
                if bk in seen or place(bk) != pe: continue
                seen.add(bk); src, row_dests, cols, anchors = plan(bk)
                if row_dests: sends.append((bk, "row", row_dests))
                if cols: sends.append((bk, "col", cols))
    # blocks from sources in my row for which I am the anchor
    seen_a = set()
    for s2 in P.stmts:
        for ie in s2.ins:
            for env in enum_at_level(P, s2, l, nb, place, ie, pe, row_only=True):
                bk = _blk(ie, env); src = place(bk)
                if src == pe or bk in seen_a: continue
                seen_a.add(bk); _, _, _, anchors = plan(bk)
                if pe[1] in anchors: sends.append((bk, "col", sorted(set(anchors[pe[1]]) - {pe})))
    recvs = []
    for s, env in ops:
        for ie in s.ins:
            bk = _blk(ie, env); src = place(bk)
            if src == pe: continue
            _, row_dests, cols, anchors = plan(bk)
            axis = "row" if pe in row_dests else ("col" if pe in cols else "anchor")
            recvs.append((bk, src, axis))
    return ops, sends, recvs


def check_pe_view(P: Program, nb: int, h: int, w: int, kind: str, b: int = 8) -> Tuple[bool, str]:
    """union over PEs and levels of pe_view == expand() (ops per PE, multicasts with dests)"""
    place = Placement(kind, h, w, nb, layers=getattr(P, "layers", {}))
    if any(s.level is None for s in P.stmts): P.fit_levels()
    S = P.expand(nb, h, w, place.home, b)
    # expand() emits step A (row casts) and step B per level only when A is non-empty: rebuild per level
    L = P.max_level(nb) + 1; si = 0
    for l in range(L):
        st = S.steps[si]; rowc = []
        if st.comms and all(ax == "row" for _, _, ax, _ in st.comms) and not st.ops:
            rowc = st.comms; si += 1; st = S.steps[si]
        si += 1
        exp_comms = sorted((bk, src, ax, tuple(ds)) for bk, src, ax, ds in list(rowc) + list(st.comms))
        exp_ops = {pe: sorted((n, tuple(i_), tuple(o)) for n, f, i_, o in ops) for pe, ops in st.ops.items()}
        got_comms = []; got_ops = {}
        for y in range(h):
            for x in range(w):
                ops, sends, recvs = pe_view(P, nb, place, (y, x), l)
                if ops: got_ops[(y, x)] = sorted((s.name, tuple(_blk(e, env) for e in s.ins), tuple(_blk(e, env) for e in s.outs)) for s, env in ops)
                got_comms += [(bk, (y, x), ax, tuple(ds)) for bk, ax, ds in sends]
                for bk, src, ax in recvs:
                    if not any(c[0] == bk and (y, x) in c[3] for c in exp_comms): return False, f"level {l}: {(y, x)} expects {bk} from {src} but no multicast reaches it"
        if sorted(got_comms) != exp_comms: return False, f"level {l}: comms differ ({len(got_comms)} vs {len(exp_comms)})"
        if got_ops != exp_ops: return False, f"level {l}: ops differ"
    return True, "ok"


# ----------------------------------------------------------------------------------------- the algorithms
def chol_program() -> Program:
    P = Program("chol", inputs=[Dom(("A", "i", "j"), [("i", "0", "nb"), ("j", "0", "i+1")])])
    P.loop("k", "0", "nb", [
        Stmt("chol", [("A", "k", "k")], [("L", "k", "k")], "b3/3"),
        Loop("i", "k+1", "nb", [Stmt("trsmrt", [("L", "k", "k"), ("A", "i", "k")], [("L", "i", "k")], "b3")]),
        Loop("i", "k+1", "nb", [
            Loop("j", "k+1", "i", [Stmt("gemm", [("L", "i", "k"), ("L", "j", "k"), ("A", "i", "j")], [("A", "i", "j")], "2*b3")]),
            Stmt("syrk", [("L", "i", "k"), ("L", "i", "k"), ("A", "i", "i")], [("A", "i", "i")], "b3"),
        ]),
    ])
    return P


def lu_program() -> Program:
    P = Program("lu", inputs=[Dom(("A", "i", "j"), [("i", "0", "nb"), ("j", "0", "nb")])])
    P.loop("k", "0", "nb", [
        Stmt("lu", [("A", "k", "k")], [("A", "k", "k")], "2*b3/3"),
        Loop("j", "k+1", "nb", [Stmt("trsm_lu", [("A", "k", "k"), ("A", "k", "j")], [("U", "k", "j")], "b3")]),
        Loop("i", "k+1", "nb", [Stmt("trsm_ru", [("A", "k", "k"), ("A", "i", "k")], [("L", "i", "k")], "b3")]),
        Loop("i", "k+1", "nb", [Loop("j", "k+1", "nb", [Stmt("gemm_sub", [("L", "i", "k"), ("U", "k", "j"), ("A", "i", "j")], [("A", "i", "j")], "2*b3")])]),
    ])
    return P


def trsm_program() -> Program:
    P = Program("trsm", inputs=[Dom(("L", "i", "j"), [("i", "0", "nb"), ("j", "0", "i+1")]), Dom(("B", "i", "j"), [("i", "0", "nb"), ("j", "0", "nb")])])
    P.loop("i", "0", "nb", [Loop("j", "0", "nb", [
        Loop("k", "0", "i", [Stmt("gemm_sub", [("L", "i", "k"), ("X", "k", "j"), ("B", "i", "j")], [("B", "i", "j")], "2*b3")]),
        Stmt("trsm", [("L", "i", "i"), ("B", "i", "j")], [("X", "i", "j")], "b3"),
    ])])
    return P


def gemm_program() -> Program:
    P = Program("gemm", inputs=[Dom(("A", "i", "k"), [("i", "0", "nb"), ("k", "0", "nb")]), Dom(("B", "k", "j"), [("k", "0", "nb"), ("j", "0", "nb")]), Dom(("C", "i", "j"), [("i", "0", "nb"), ("j", "0", "nb")])])
    P.loop("k", "0", "nb", [Loop("i", "0", "nb", [Loop("j", "0", "nb", [Stmt("gemm_add", [("A", "i", "k"), ("B", "k", "j"), ("C", "i", "j")], [("C", "i", "j")], "2*b3")])])])
    return P


def chol_layered_program(c: int, tree=None, shift=(0, 2)) -> Program:
    """2.5D Cholesky as a SYMBOLIC program: the k loop is written k = c*kk + l so the layer l is a loop variable
    (no modulo in the indices); the partial of layer l for block (i, j) is ("P", i, c*j + l) -- the column index
    carries the layer, Placement.layers decodes it.  The folds (reduce_tree over the layers, in-place adds) stand
    right before the first non-update read of A(i, k): before potrf for (k, k), before trsmrt for (i, k).
    Every layer is folded for every column (unused partials are zero), which keeps the program uniform in k."""
    import reduce_tree as RT, layering as LY
    tree = tree or LY.tree_family("binary", c)
    folds = LY.fold_sequence(tree); root = tree.holder
    K = f"{c}*kk + l"
    def fmt(a: Aff) -> str:
        parts = [f"{int(x)}*{v}" if x != 1 else v for v, x in a.c.items() if x]
        if a.k or not parts: parts.append(str(int(a.k)))
        return " + ".join(parts)
    def Pb(i, j, lay):                                    # ("P", i, c*j + layer)  with j, layer expressions
        col = Aff.parse(j).scale(c) + Aff.parse(lay)
        return ("P", i, fmt(col))
    def fold_stmts(i, k):                      # i, k: strings
        out = []
        for dst, src in folds: out.append(Stmt("add", [Pb(i, k, dst), Pb(i, k, src)], [Pb(i, k, dst)], "0"))
        out.append(Stmt("add", [("A", i, k), Pb(i, k, root)], [("A", i, k)], "0"))
        return out
    P = Program(f"chol_c{c}", inputs=[Dom(("A", "i", "j"), [("i", "0", "nb"), ("j", "0", "i+1")]),
                                       Dom(("P", "i", f"{c}*j + l"), [("l", "0", str(c)), ("i", "0", "nb"), ("j", "0", "i+1")])])
    P.c = c; P.layers = {"P": (c, shift[0], shift[1])}
    P.loop("kk", "0", "nb_c", [Loop("l", "0", str(c), fold_stmts(K, K) + [
        Stmt("chol", [("A", K, K)], [("L", K, K)], "b3/3"),
        Loop("i", f"{K} + 1", "nb", fold_stmts("i", K) + [Stmt("trsmrt", [("L", K, K), ("A", "i", K)], [("L", "i", K)], "b3")]),
        Loop("i", f"{K} + 1", "nb", [
            Loop("j", f"{K} + 1", "i", [Stmt("gemm", [("L", "i", K), ("L", "j", K), Pb("i", "j", "l")], [Pb("i", "j", "l")], "2*b3")]),
            Stmt("syrk", [("L", "i", K), ("L", "i", K), Pb("i", "i", "l")], [Pb("i", "i", "l")], "b3"),
        ])])])
    return P


PROGRAMS = {"chol": chol_program, "lu": lu_program, "trsm": trsm_program, "gemm": gemm_program}
DAGS = {"chol": lambda nb, b: BD.cholesky_dag(nb, b), "lu": BD.lu_dag, "trsm": lambda nb, b: BD.trsm_dag(nb, nb, b), "gemm": lambda nb, b: BD.gemm_dag(nb, nb, nb, b)}


# ----------------------------------------------------------------------------------------- equivalence
def same_dag(g1: BD.BlockDAG, g2: BD.BlockDAG) -> Tuple[bool, str]:
    if g1.inputs != g2.inputs: return False, "inputs differ"
    o1 = sorted((o.name, tuple(o.ins), tuple(o.outs), round(o.flops, 6)) for o in g1.ops)
    o2 = sorted((o.name, tuple(o.ins), tuple(o.outs), round(o.flops, 6)) for o in g2.ops)
    if o1 != o2: return False, f"ops differ ({len(o1)} vs {len(o2)})"
    if g1.levels() and sorted(g1.levels()) != sorted(g2.levels()): return False, "levels differ"
    return True, "ok"


def same_schedule(S1: DF.DFSchedule, S2: DF.DFSchedule) -> Tuple[bool, str]:
    if len(S1.steps) != len(S2.steps): return False, f"{len(S1.steps)} vs {len(S2.steps)} steps"
    for i, (a, b_) in enumerate(zip(S1.steps, S2.steps)):
        ca = sorted((bk, src, ax, tuple(ds)) for bk, src, ax, ds in a.comms); cb = sorted((bk, src, ax, tuple(ds)) for bk, src, ax, ds in b_.comms)
        if ca != cb: return False, f"step {i}: comms differ"
        oa = {pe: sorted((n, tuple(i_), tuple(o)) for n, f, i_, o in ops) for pe, ops in a.ops.items()}
        ob = {pe: sorted((n, tuple(i_), tuple(o)) for n, f, i_, o in ops) for pe, ops in b_.ops.items()}
        if oa != ob: return False, f"step {i}: ops differ"
    if S1.required != S2.required: return False, "required sets differ"
    return True, "ok"


if __name__ == "__main__":
    import sys
    bad = 0
    for alg, mk in PROGRAMS.items():
        P = mk(); fits = P.fit_levels()
        print(f"{alg}: levels " + "; ".join(f"{k}: {' + '.join(f'{int(c)}*{v}' for v, c in a.items() if c) or '0'} + {int(c0)}" for k, (a, c0) in fits.items()))
        for nb in (4, 6, 8):
            ok, msg = same_dag(P.instantiate(nb, 8), DAGS[alg](nb, 8))
            if not ok: bad += 1; print(f"  DAG nb={nb}: {msg}")
            for (h, w) in ((4, 4), (8, 8), (2, 4)):
                for pname in ("cyclic", "blocked"):
                    if pname == "blocked" and (nb % h or nb % w): continue           # blocked_home needs nb multiple of the grid
                    place = DF.cyclic_home(h, w) if pname == "cyclic" else DF.blocked_home(h, w, nb)
                    S1 = P.expand(nb, h, w, place, 8); S2 = BD.schedule(DAGS[alg](nb, 8), h, w, place, 8)
                    ok, msg = same_schedule(S1, S2)
                    if not ok: bad += 1; print(f"  schedule nb={nb} {h}x{w} {pname}: {msg}")
        print(f"  instantiate == hand DAG and expand == blockdag.schedule for nb in (4,6,8) x grids (4x4, 8x8, 2x4) x placements: {'OK' if not bad else 'FAIL'}")
        for nb, (h, w), kind in ((6, (4, 4), "cyclic"), (8, (4, 4), "blocked"), (8, (8, 8), "cyclic"), (9, (2, 4), "cyclic"), (8, (2, 4), "blocked")):
            ok, msg = check_pe_view(P, nb, h, w, kind)
            if not ok: bad += 1
            print(f"  PE view (px,py,l)-local == expand: nb={nb} {h}x{w} {kind}: {msg}")
    sys.exit(1 if bad else 0)
