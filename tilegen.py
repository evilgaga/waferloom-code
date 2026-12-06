"""
tilegen.py -- our own vectoriser for tile kernels (layer 0), 2026-11-24.

A tile kernel is written ONCE as scalar loops over affine array accesses (the "tile IR").  tilegen decides
which loop becomes the vector (DSD) dimension, proves it legal, and emits CSL with one DSD builtin per
vectorised statement; statements it cannot vectorise stay scalar loops.  The same IR is executed by a
Python interpreter, so the numpy executor and the reference check need no per-kernel code either.

    K = Kernel("lu", arrays={"A": 2}, dims={"b": b})
    with K.loop("k", 0, "b"):
        with K.loop("i", "k+1", "b"):
            K.assign(A("i","k"), A("i","k") / A("k","k"))                  # column scale (vector along i)
        with K.loop("i", "k+1", "b"):
            with K.loop("j", "k+1", "b"):
                K.assign(A("i","j"), A("i","j") - A("i","k") * A("k","j"))   # rank-1 update (vector along j)

Vectorisation rule (why it matches what pe_bench measured): a statement is vectorised along the innermost loop
v when (1) its target depends on v (so it is an elementwise/axpy op, never a reduction -- reductions along the
vector would need a scalar-destination DSD op), (2) every access is affine in v with a constant stride, (3) no
read of the target's array can touch an element the same statement writes in another v-iteration (proved with
interval arithmetic on the affine index differences and the loop bounds), and (4) the statement has one of the
shapes a CSL builtin provides: mov, add/sub, mul by scalar, fmac with a scalar coefficient.  When the innermost
loop is a reduction, the pass tries to interchange it with the enclosing loop (legal when the two loops carry
no dependence -- the classic axpy/outer-product trick that made the outer-product GEMM form cheapest).

Cost (pe_model constants, simulator fit): a vector statement costs O_dsd + len/rate per execution, a scalar
statement O_scalar per execution; tilegen.cost(K) sums them over the (symbolic) iteration counts for given dims.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union
import itertools, math, re
import numpy as np

O_DSD, RATE, O_SCALAR, O_LOOP = 13.6, 1.141, 26.3, 8.0
O_TERM = 4.0            # per extra arithmetic term of a scalar statement (a 9-term stencil update is one statement); to be calibrated
# KERNEL_FORM (2026-12-02): "vector" = one DSD builtin per term (the only form until now), "scalar" = plain loops over the
# elements (no DSD set-up cost: cheaper when the tile is tiny), "auto" = the cheaper of the two under cost()
KERNEL_FORM = "vector"   # "auto" once O_TERM / O_SCALAR are calibrated (experiments/sim8 kernel-form probes)
# Tile cost form (2026-12-02, experiments/fit_tile.py).  The tile1 packages (batch4 G3, CS-3, one PE) ran 2.3-2.6x the
# formula: chol b=8 3,534 / chol b=16 10,479 / lu b=16 9,356 against 1,353 / 4,748 / 4,130.  Cause: every vector statement
# was priced with the v2_outer fit (a hoisted 2-D DSD, 13.6 + len/1.141), but inside loops tilegen emits 1-D statements
# whose DSDs move per call (@increment_dsd_offset / @set_dsd_length) with a scalar operand read from memory -- exactly
# the v1_rowfmacs benchmark (pe_model.FIT: 34.3 + len/0.498).  "measured": 1-D statements take the v1 fit, 2-D (mem4d)
# statements keep v2_outer, a math.sqrt_f32 costs O_SQRT, a kernel call costs O_CALL (prologue DSD set-up + dispatch).
# "lean": the previous formula, kept so the model values computed before 2026-12-02 stay reproducible.
TILE_COST = "measured"
O_DSD_1D, RATE_1D = 34.3, 0.506          # pe_model.FIT["v1_rowfmacs"] 34.3 + len/0.498; RATE refit 2026-12-03 (fit_unified.py)
# 2-D (mem4d) statements under "measured" (2026-12-03, experiments/fit_outer.py on the ten batch8/batch9 CS-3 points):
# the v2_outer bench fit (13.6 + len*len2/1.141) under-priced the outer-product tiles by 21-39%; refit 77.1 + n/1.371
# halves the rms log error of the dense points (0.257 -> 0.128) and restores the measured b=8 over b=4 order.
O_DSD_2D, RATE_2D = 124.0, 3.96        # fit_unified.py, 30 points (one model for every kernel, 2026-12-03); fit_outer.py alone gave 77.1 / 1.371
O_SQRT = 41.9                            # fit_tile.py, tile1 (fitted together with the 840-cycle single-PE constant)
O_CALL = 0.0                             # per kernel call.  tile1 alone gives 840, but end to end (fit_tile.py --dense, nine
                                         # CS-3 points) 0 fits best and 300 is worse: the 840 is the single-PE package's own
                                         # window (enable_tsc, first step task), and a schedule's per-op control is cost_dag.TASK
_FORM_OVERRIDE = None


# ------------------------------------------------------------------------------------------ affine expressions
class Aff:
    """affine form  c0 + sum c_v * v  over loop variables / dims"""
    def __init__(self, c: Dict[str, float] = None, k: float = 0.0):
        self.c = {v: x for v, x in (c or {}).items() if x != 0}; self.k = k
    @staticmethod
    def parse(s) -> "Aff":
        if isinstance(s, Aff): return s
        if isinstance(s, (int, float)): return Aff({}, float(s))
        # tiny parser: terms separated by +/-, each "a*v", "v", "a"
        out = Aff(); sign = 1; tok = ""
        for ch in s.replace(" ", "") + "+":
            if ch in "+-":
                if tok:
                    if "*" in tok: a, v = tok.split("*"); out = out + Aff({v: sign * float(a)})
                    elif tok.replace(".", "").isdigit(): out = out + Aff({}, sign * float(tok))
                    else: out = out + Aff({tok: sign * 1.0})
                tok = ""; sign = 1 if ch == "+" else -1
            else: tok += ch
        return out
    def __add__(self, o): o = Aff.parse(o); c = dict(self.c); [c.__setitem__(v, c.get(v, 0) + x) for v, x in o.c.items()]; return Aff(c, self.k + o.k)
    def __sub__(self, o): o = Aff.parse(o); return self + Aff({v: -x for v, x in o.c.items()}, -o.k)
    def scale(self, a): return Aff({v: a * x for v, x in self.c.items()}, a * self.k)
    def coeff(self, v): return self.c.get(v, 0.0)
    def without(self, v): return Aff({u: x for u, x in self.c.items() if u != v}, self.k)
    def is_const(self): return not self.c
    def subst(self, env: Dict[str, float]) -> float:
        return self.k + sum(x * env[v] for v, x in self.c.items())
    def __str__(self):
        parts = [f"{int(x) if x == int(x) else x}*{v}" if x != 1 else v for v, x in self.c.items()]
        if self.k or not parts: parts.append(str(int(self.k) if self.k == int(self.k) else self.k))
        return " + ".join(parts).replace("+ -", "- ")
    def csl(self, env_names: Dict[str, str] = None) -> str:
        parts = []; k = self.k
        for v, x in self.c.items():
            if v in _DIMS: k += x * _DIMS[v]; continue
            name = (env_names or {}).get(v, v)
            parts.append(name if x == 1 else f"({int(x)} * {name})" if x == int(x) else f"({x} * {name})")
        if k: parts.append(str(int(k)) if k == int(k) else str(k))
        return " + ".join(parts) if parts else "0"


# ------------------------------------------------------------------------------------------ the tile IR
@dataclass
class Acc:
    arr: str; idx: Tuple[Aff, ...]

@dataclass
class Const:
    v: float

@dataclass
class Bin:
    op: str; a: "Expr"; b: "Expr"

@dataclass
class Call:
    fn: str; a: "Expr"

Expr = Union[Acc, Const, Bin, Call]

@dataclass
class Loop:
    var: str; lo: Aff; hi: Aff; body: List["Node"] = field(default_factory=list)

@dataclass
class Assign:
    target: Acc; expr: Expr

Node = Union[Loop, Assign]


class Kernel:
    def __init__(self, name: str, arrays: Dict[str, int], dims: Dict[str, int], streams: Dict[str, str] = None):
        """streams: {array: "in"} -- the array is NOT in memory: its elements arrive on a fabric input queue and are
        consumed straight by the DSD op that reads them (a fabric DSD as operand).  Constraint checked by
        vectorise(): a stream array is read by exactly one vector statement, in element order, each element once.
        The generated function takes the queue index for a stream argument instead of a store offset."""
        self.name = name; self.arrays = arrays; self.dims = dict(dims); self.body: List[Node] = []; self._stack: List[Loop] = []
        self.streams = dict(streams or {})
        self.tmp: Dict[str, Tuple[int, ...]] = {}      # scratch arrays (not arguments): tile-level scratch memory
    def scratch(self, arr, shape):
        """a scratch array of the kernel: lives in SCRATCH_ARRAY, not passed by the caller"""
        self.tmp[arr] = tuple(shape); return self.A(arr)
    # building
    def A(self, arr):
        k = self
        class _Arr:
            def __call__(self, *idx): return Acc(arr, tuple(Aff.parse(i) for i in idx))
        return _Arr()
    def loop(self, var, lo, hi):
        k = self; L = Loop(var, Aff.parse(lo), Aff.parse(hi))
        class _Ctx:
            def __enter__(s): (k._stack[-1].body if k._stack else k.body).append(L); k._stack.append(L); return L
            def __exit__(s, *a): k._stack.pop()
        return _Ctx()
    def assign(self, target: Acc, expr):
        (self._stack[-1].body if self._stack else self.body).append(Assign(target, _ex(expr)))
    # arrays as positional args of the emitted function: outs first is the convention used by the schedule
    def args(self) -> List[str]: return list(self.arrays)


def _ex(e) -> Expr:
    if isinstance(e, (int, float)): return Const(float(e))
    return e

# operator sugar on Acc / Expr
def _bin(op):
    def f(a, b): return Bin(op, _ex(a), _ex(b))
    return f
for _cls in (Acc, Const, Bin, Call):
    _cls.__add__ = _bin("+"); _cls.__sub__ = _bin("-"); _cls.__mul__ = _bin("*"); _cls.__truediv__ = _bin("/")
    _cls.__radd__ = lambda a, b: Bin("+", _ex(b), a); _cls.__rsub__ = lambda a, b: Bin("-", _ex(b), a); _cls.__rmul__ = lambda a, b: Bin("*", _ex(b), a)
def sqrt(e): return Call("sqrt", _ex(e))
def fmin(a, b): return Bin("min", _ex(a), _ex(b))
def fmax(a, b): return Bin("max", _ex(a), _ex(b))


# ------------------------------------------------------------------------------------------ analysis
def _accs(e: Expr) -> List[Acc]:
    if isinstance(e, Acc): return [e]
    if isinstance(e, Const): return []
    if isinstance(e, Call): return _accs(e.a)
    return _accs(e.a) + _accs(e.b)


def _depends(e: Expr, v: str) -> bool:
    return any(any(i.coeff(v) != 0 for i in a.idx) for a in _accs(e))


def _bounds_env(loops: List[Loop]) -> Dict[str, Tuple[Aff, Aff]]:
    return {L.var: (L.lo, L.hi - 1) for L in loops}          # inclusive upper bound


def _lower(e: Aff, env: Dict[str, Tuple[Aff, Aff]], order: List[str]) -> float:
    """lower bound of an affine expression under the loop bounds (substitute inner variables first)"""
    e = Aff(dict(e.c), e.k)
    for v in reversed(order):
        x = e.coeff(v)
        if x == 0: continue
        lo, hi = env[v]
        e = e.without(v) + (lo if x > 0 else hi).scale(x)
    for v, x in list(e.c.items()):                    # kernel dimensions (r, bx, ...) are known constants
        if v in _DIMS: e = e.without(v) + Aff({}, x * _DIMS[v])
    return e.k if e.is_const() else -math.inf


def _upper(e: Aff, env, order) -> float: return -_lower(e.scale(-1), env, order)


def _never_equal(d: Tuple[Aff, ...], env, order) -> bool:
    """the index difference d (target - read) is never the zero vector"""
    for comp in d:
        if _lower(comp, env, order) >= 1 or _upper(comp, env, order) <= -1: return True
    return False


# ------------------------------------------------------------------------------------------ vectorisation
@dataclass
class VecStmt:
    """a statement vectorised along `v`: one DSD builtin.  With v2 set it is a 2-D operation (mem4d_dsd): the
    outer loop variable v2 of length2 (constant) is folded into the same DSD -- one instruction per statement for
    the whole tile instead of one per row (VECTORISE_2D, 2026-11-26)."""
    builtin: str; dst: Acc; srcs: List[Acc]; scalars: List[str]; v: str; length: Aff; const: Optional[float] = None; lo: Aff = None
    v2: Optional[str] = None; length2: Optional[Aff] = None; lo2: Optional[Aff] = None


def _shape(st: Assign, v: str) -> Optional[Tuple[str, List[Acc], List[Expr], Optional[float]]]:
    """match the statement against the builtin shapes; returns (builtin, vector sources, scalar exprs, const)"""
    t, e = st.target, st.expr
    same = lambda a: isinstance(a, Acc) and a.arr == t.arr and all((x - y).is_const() and (x - y).k == 0 for x, y in zip(a.idx, t.idx))
    vec = lambda a: isinstance(a, Acc) and _depends(a, v)
    sca = lambda a: not _depends(a, v) and not isinstance(a, Call) and not isinstance(a, Bin) or (isinstance(a, Bin) and not _depends(a, v)) or (isinstance(a, Call) and not _depends(a, v))
    if isinstance(e, Const): return ("fmovs", [], [e], e.v)
    if isinstance(e, Acc): return ("fmovs", [e], [], None) if vec(e) else ("fmovs", [], [e], None)
    if isinstance(e, Bin):
        a, b = e.a, e.b
        if e.op in "+-":
            if vec(a) and vec(b) and isinstance(a, Acc) and isinstance(b, Acc): return ("fadds" if e.op == "+" else "fsubs", [a, b], [], None)
            if same(a) and isinstance(b, Bin) and b.op == "*":            # dst = dst +- s * src  |  dst +- src * s
                x, y = b.a, b.b
                if vec(x) and isinstance(x, Acc) and sca(y): return ("fmacs", [a, x], [y], -1.0 if e.op == "-" else 1.0)
                if vec(y) and isinstance(y, Acc) and sca(x): return ("fmacs", [a, y], [x], -1.0 if e.op == "-" else 1.0)
            if isinstance(a, Acc) and vec(a) and sca(b): return ("fadds" if e.op == "+" else "fsubs", [a], [b], None)
        if e.op == "*":
            if vec(a) and vec(b) and isinstance(a, Acc) and isinstance(b, Acc): return ("fmuls", [a, b], [], None)    # elementwise: @fmuls(dst, dsd, dsd)
            if vec(a) and isinstance(a, Acc) and sca(b): return ("fmuls", [a], [b], None)
            if vec(b) and isinstance(b, Acc) and sca(a): return ("fmuls", [b], [a], None)
        if e.op == "/" and vec(a) and isinstance(a, Acc) and sca(b): return ("fdivs", [a], [b], None)
        if e.op in ("min", "max") and VECTOR_MINMAX:                      # @fmaxs; min(s, x) = -max(-s, -x) (three ops)
            if vec(a) and isinstance(a, Acc) and sca(b): return ("f" + e.op + "s", [a], [b], None)
            if vec(b) and isinstance(b, Acc) and sca(a): return ("f" + e.op + "s", [b], [a], None)
    return None


def _vectorisable(st: Assign, v: str, loops: List[Loop]) -> bool:
    t = st.target
    if not _depends(t, v): return False                                           # reduction / scalar target
    env = _bounds_env(loops); order = [L.var for L in loops]
    for a in _accs(st.expr):
        for i in a.idx:
            if i.coeff(v) not in (0, 1, -1) and i.coeff(v) != int(i.coeff(v)): return False
        if a.arr == t.arr:
            d = tuple(x - y for x, y in zip(t.idx, a.idx))
            if all(c.is_const() and c.k == 0 for c in d): continue                  # the same element (in place)
            if _depends(a, v):
                # read moves with v: safe only when it moves exactly like the target (then it is the same element
                # for the same v and a different one otherwise) -- a shifted read (A[i] = A[i+1]) is loop-carried
                if any(c.coeff(v) != 0 for c in d): return False
                if not _never_equal(d, env, order): return False
            else:
                # scalar read: must not be any element the vector writes  (target(v') == read for some v')
                if not _never_equal(d, env, order): return False
    return _shape(st, v) is not None


def vectorise(K: Kernel) -> Tuple[List[Node], Dict]:
    """returns a new body where loops whose statements all vectorise along their own variable are replaced by
    VecStmt nodes (the loop disappears), plus a report.  A loop whose only child is a loop with a single
    statement that vectorises along the OUTER variable is interchanged: the inner loop stays scalar and runs the
    vector statement along the outer variable."""
    report = {"vector": 0, "scalar": 0, "interchanged": 0}
    global _DIMS
    _DIMS = dict(_DIMS, **K.dims)
    if (_FORM_OVERRIDE or KERNEL_FORM) == "scalar":
        # plain loops; consecutive nests with the same bounds are fused into one, so the terms of an element-wise
        # update run in one loop body (one address computation per term, no DSD set-up)
        body = _fuse_loops(list(K.body))
        trips = _trips(body, dict(_DIMS))
        if UNROLL_SCALAR and trips is not None and trips <= UNROLL_SCALAR:
            body = _unroll(body, dict(_DIMS)); report["unrolled"] = trips
        def cnt(nodes): return sum(cnt(n.body) if isinstance(n, Loop) else 1 for n in nodes)
        report["scalar"] = cnt(body); report["form"] = "scalar"
        return body, report
    def rec(nodes: List[Node], loops: List[Loop]) -> List[Node]:
        out = []
        if VECTOR_MINMAX: nodes = _split_minmax(nodes)
        for n in nodes:
            if isinstance(n, Assign):
                out.append(n); continue
            L = n; inner_loops = loops + [L]
            stmts = [x for x in L.body if isinstance(x, Assign)]
            # 0. 2-D: this loop's only child is a loop whose statements all vectorise along the inner variable AND
            #    along this one, with rectangular constant bounds -> one mem4d operation per statement
            if VECTORISE_2D and len(L.body) == 1 and isinstance(L.body[0], Loop):
                I = L.body[0]; ist = [x for x in I.body if isinstance(x, Assign)]
                lens_const = all(c.is_const() or all(u in _DIMS for u in c.c) for c in (L.hi - L.lo, I.hi - I.lo))
                if ist and len(ist) == len(I.body) and _interchange_legal(L, I) and lens_const \
                        and all(_vectorisable(x, I.var, inner_loops + [I]) and _vectorisable(x, L.var, inner_loops + [I]) and _no_stream(x) and _bcast_ok(x, I, L) for x in ist):
                    keep = _choose_2d(ist, I, L)                  # the DSR budget decides which statements stay 2-D
                    for x in ist:
                        b, srcs, scal, c = _shape(x, I.var)
                        bc = _bcast_scalars(x, I, L)
                        if bc and keep[id(x)]:                    # outer product: the scalar moving with L is a broadcast vector
                            srcs = list(srcs) + bc; scal = [s_ for s_ in scal if s_ not in bc]
                            report["outer"] = report.get("outer", 0) + 1
                        elif bc:                                  # demoted: the 1-D row form cannot take a broadcast either
                            keep[id(x)] = True; srcs = list(srcs) + bc; scal = [s_ for s_ in scal if s_ not in bc]
                        if keep[id(x)]:
                            if _splittable(x, I):              # dst = a op b -> dst = a; dst = dst op b (two mem4d slots)
                                out.append(VecStmt("fmovs", x.target, [srcs[0]], [], I.var, I.hi - I.lo, None, I.lo, L.var, L.hi - L.lo, L.lo))
                                out.append(VecStmt(b, x.target, [x.target, srcs[1]], [], I.var, I.hi - I.lo, c, I.lo, L.var, L.hi - L.lo, L.lo))
                                report["split3"] = report.get("split3", 0) + 1
                            else:
                                out.append(VecStmt(b, x.target, srcs, [_scalar_csl(s_, I.var) for s_ in scal], I.var, I.hi - I.lo, c, I.lo, L.var, L.hi - L.lo, L.lo))
                            report["vector"] += 1
                            report["vector2d"] = report.get("vector2d", 0) + 1
                        else:                                     # 1-D rows under the outer loop (mem1d operands)
                            out.append(Loop(L.var, L.lo, L.hi, [VecStmt(b, x.target, srcs, [_scalar_csl(s_, I.var) for s_ in scal], I.var, I.hi - I.lo, c, I.lo)])); report["vector"] += 1
                            report["demoted1d"] = report.get("demoted1d", 0) + 1
                    continue
            # 1. all statements of this loop vectorise along its own variable -> elide the loop
            if stmts and len(stmts) == len(L.body) and all(_vectorisable(x, L.var, inner_loops) for x in stmts):
                for x in stmts:
                    b, srcs, scal, c = _shape(x, L.var)
                    out.append(VecStmt(b, x.target, srcs, [_scalar_csl(s_, L.var) for s_ in scal], L.var, L.hi - L.lo, c, L.lo)); report["vector"] += 1
                continue
            # 2. interchange: this loop's single child is a loop with a single statement vectorisable along OUR variable
            if len(L.body) == 1 and isinstance(L.body[0], Loop):
                I = L.body[0]
                if len(I.body) == 1 and isinstance(I.body[0], Assign) and not _vectorisable(I.body[0], I.var, inner_loops + [I]) \
                        and _interchange_legal(L, I) and _vectorisable(I.body[0], L.var, inner_loops + [I]):
                    x = I.body[0]; b, srcs, scal, c = _shape(x, L.var)
                    out.append(Loop(I.var, I.lo, I.hi, [VecStmt(b, x.target, srcs, [_scalar_csl(s_, L.var) for s_ in scal], L.var, L.hi - L.lo, c, L.lo)])); report["interchanged"] += 1
                    continue
            # 3. keep the loop; recurse into nested loops; plain statements stay scalar
            body = rec(L.body, inner_loops)
            report["scalar"] += sum(1 for x in body if isinstance(x, Assign))
            out.append(Loop(L.var, L.lo, L.hi, body))
        return out
    body = rec(K.body, [])
    report["scalar"] += sum(1 for x in body if isinstance(x, Assign))
    for arr in getattr(K, "streams", {}):
        _check_stream(K, body, arr)
    return body, report


# VECTOR_MINMAX (2026-12-05, batch21): min/max of a vector and a scalar was a scalar loop (no vector shape), so the
# clamp of Gray-Scott ran element by element.  max is @fmaxs(dst, src, s); min(s, x) = -max(-s, -x).  A nested clamp
# x = max(lo, min(hi, e)) is split into one statement per bound first.  WL_VECTOR_MINMAX=0 restores the scalar loop.
VECTOR_MINMAX = __import__("os").environ.get("WL_VECTOR_MINMAX", "1") != "0"


def _split_minmax(nodes: List[Node]) -> List[Node]:
    """x = op(s, e) with s scalar and e not a plain read  ->  x = e; x = op(s, x)   (recursively)"""
    def is_scalar(e): return isinstance(e, Const)
    out: List[Node] = []
    for n in nodes:
        if isinstance(n, Assign) and isinstance(n.expr, Bin) and n.expr.op in ("min", "max"):
            a, b = n.expr.a, n.expr.b
            s_, e_ = (a, b) if is_scalar(a) else (b, a) if is_scalar(b) else (None, None)
            if s_ is not None and not isinstance(e_, Acc):
                out.extend(_split_minmax([Assign(n.target, e_)]))
                out.append(Assign(n.target, Bin(n.expr.op, s_, n.target))); continue
        out.append(Loop(n.var, n.lo, n.hi, _split_minmax(n.body)) if isinstance(n, Loop) else n)
    return out


# UNROLL_SCALAR (2026-12-05, batch18): the scalar form of a tiny tile spent ~98 cycles per cell of the 9-point update
# (heat 4x6 t=2: 392 of 551 cycles per step), most of it loop control and run-time index arithmetic.  A scalar nest
# whose statements execute at most UNROLL_SCALAR times in all (a 9-point update on a 4x4 tile: 144) is emitted as
# straight-line code with constant offsets.
# WL_UNROLL_SCALAR=0 restores the loops.
UNROLL_SCALAR = int(__import__("os").environ.get("WL_UNROLL_SCALAR", "160"))


def _psub(a: Aff, env: Dict[str, float]) -> Aff:
    """partial substitution: the variables bound in env become constants"""
    k = a.k; c = {}
    for v, x in a.c.items():
        if v in env: k += x * env[v]
        else: c[v] = x
    return Aff(c, k)


def _esub(e, env):
    if isinstance(e, Acc): return Acc(e.arr, tuple(_psub(d, env) for d in e.idx))
    if isinstance(e, Bin): return Bin(e.op, _esub(e.a, env), _esub(e.b, env))
    if isinstance(e, Call): return Call(e.fn, _esub(e.a, env))
    return e


def _trips(nodes: List[Node], env: Dict[str, float]) -> Optional[int]:
    """statement executions of a nest with constant bounds, None when a bound is not known at compile time"""
    tot = 0
    for n in nodes:
        if isinstance(n, Loop):
            if any(v not in env for v in list(n.lo.c) + list(n.hi.c)): return None
            lo, hi = int(round(n.lo.subst(env))), int(round(n.hi.subst(env)))
            for x in range(lo, hi):
                e2 = dict(env); e2[n.var] = x
                t = _trips(n.body, e2)
                if t is None: return None
                tot += t
        else: tot += 1
    return tot


def _unroll(nodes: List[Node], env: Dict[str, float]) -> List[Node]:
    out: List[Node] = []
    for n in nodes:
        if isinstance(n, Loop):
            lo, hi = int(round(n.lo.subst(env))), int(round(n.hi.subst(env)))
            for x in range(lo, hi):
                e2 = dict(env); e2[n.var] = x; out.extend(_unroll(n.body, e2))
        else:
            out.append(Assign(_esub(n.target, env), _esub(n.expr, env)))
    return out


class AccChain:
    """consecutive scalar statements  t = e0; t = f(t, e1); t = f(t, e2) ...  of one target element: the running value
    stays in a local register and is stored once (scalar kernel form)"""
    def __init__(self, target: Acc, first: Expr, rest: List[Expr]): self.target, self.first, self.rest = target, first, rest


class _AccRef:
    """marker for 'the accumulator' inside a chain expression"""
    pass


def _same_acc(a: Acc, b: Acc) -> bool:
    return a.arr == b.arr and len(a.idx) == len(b.idx) and all(str(x) == str(y) for x, y in zip(a.idx, b.idx))


def _reads_target(e: Expr, t: Acc) -> bool:
    return any(_same_acc(a, t) for a in _accs(e))


def _subst_target(e: Expr, t: Acc):
    """the expression with every read of the target element replaced by the accumulator"""
    if isinstance(e, Acc): return Call("acc", e) if _same_acc(e, t) else e
    if isinstance(e, Bin): return Bin(e.op, _subst_target(e.a, t), _subst_target(e.b, t))
    if isinstance(e, Call): return Call(e.fn, _subst_target(e.a, t)) if e.fn != "acc" else e
    return e


def _accumulate(nodes: List[Node]) -> List[Node]:
    """group consecutive Assigns to one element where each later one reads it (scalar form only: VecStmts untouched)"""
    out: List[Node] = []; i = 0
    while i < len(nodes):
        n = nodes[i]
        if isinstance(n, Assign) and not _reads_target(n.expr, n.target):
            j = i + 1; rest = []
            while j < len(nodes) and isinstance(nodes[j], Assign) and _same_acc(nodes[j].target, n.target) and _reads_target(nodes[j].expr, n.target):
                rest.append(nodes[j].expr); j += 1
            if rest: out.append(AccChain(n.target, n.expr, rest)); i = j; continue
        out.append(n); i += 1
    return out


def _fuse_loops(nodes: List[Node], outer=()) -> List[Node]:
    """merge consecutive loops with the same variable and bounds (recursively); statement order is kept, which is
    legal for element-wise statements (every target index moves with the loop variables, so a later statement reads
    what an earlier one wrote at the same index, as in the unfused nests)"""
    out: List[Node] = []
    for n in nodes:
        if isinstance(n, Loop) and out and isinstance(out[-1], Loop) and out[-1].var == n.var \
                and str(out[-1].lo) == str(n.lo) and str(out[-1].hi) == str(n.hi) \
                and _elementwise(out[-1], outer) and _elementwise(n, outer):
            out[-1] = Loop(n.var, n.lo, n.hi, _fuse_loops(out[-1].body + n.body, outer + (n.var,)))
        else:
            out.append(Loop(n.var, n.lo, n.hi, _fuse_loops(n.body, outer + (n.var,))) if isinstance(n, Loop) else n)
    return out


def _elementwise(L: Loop, outer=()) -> bool:
    vs = set(outer)
    def collect(L_):
        vs.add(L_.var)
        for x in L_.body:
            if isinstance(x, Loop): collect(x)
    collect(L)
    def rec(nodes):
        for n in nodes:
            if isinstance(n, Loop):
                if not rec(n.body): return False
            elif any(not (d.is_const() or any(v in d.c for v in vs)) for d in n.target.idx): return False
        return True
    return rec(L.body)


def _check_stream(K: Kernel, body: List[Node], arr: str):
    """a stream array must be consumed by exactly ONE vector statement, not under any extra loop, whose accesses
    enumerate the elements in row-major order exactly once: flattened index = v + (outer row loop) * cols."""
    rows_cols = None
    if hasattr(K, "shapes"): rows_cols = K.shapes[K.args().index(arr)]
    hits = []
    def rec(nodes, loops):
        for n in nodes:
            if isinstance(n, Loop): rec(n.body, loops + [n])
            elif isinstance(n, Assign):
                if any(a.arr == arr for a in _accs(n.expr)) or n.target.arr == arr: raise ValueError(f"stream {arr} in a scalar statement of {K.name}")
            else:
                if n.dst.arr == arr: raise ValueError(f"stream {arr} is written in {K.name} (only input streams are supported)")
                for a in n.srcs:
                    if a.arr == arr: hits.append((n, loops, a))
    rec(body, [])
    if len(hits) != 1: raise ValueError(f"stream {arr} must be read by exactly one vector statement in {K.name}, found {len(hits)}")
    vs, loops, a = hits[0]
    ndim = K.arrays[arr]
    cols = rows_cols[1] if rows_cols and ndim == 2 else 1
    flat = a.idx[-1] if ndim == 1 else a.idx[0].scale(cols) + a.idx[1]
    if flat.coeff(vs.v) != 1: raise ValueError(f"stream {arr}: the vector must walk it with unit stride ({flat})")
    if (vs.lo + Aff({}, 0)).subst({**{v: 0 for v in flat.c}, **K.dims}) != 0 and flat.without(vs.v).k != 0: pass
    outer = [L for L in loops]
    others = [v for v in flat.c if v != vs.v]
    if len(others) > 1 or any(v not in [L.var for L in outer] for v in others): raise ValueError(f"stream {arr}: index {flat} not sequential in {K.name}")
    if len(outer) > 1: raise ValueError(f"stream {arr}: consumed under {len(outer)} loops in {K.name} (re-read)")
    if others:
        u = others[0]; L = outer[0]
        if flat.coeff(u) != cols or L.lo.subst(K.dims) != 0: raise ValueError(f"stream {arr}: rows not sequential ({flat}, lo {L.lo})")
    elif outer: raise ValueError(f"stream {arr}: read repeatedly under loop {outer[0].var} in {K.name}")


def _no_stream(st: Assign) -> bool:
    """stream (fabric) operands stay 1-D: a 2-D fabric DSD is not supported"""
    return True


def _interchange_legal(outer: Loop, inner: Loop) -> bool:
    """the inner loop's bounds must not depend on the outer variable (rectangular) for the simple swap we emit"""
    return inner.lo.coeff(outer.var) == 0 and inner.hi.coeff(outer.var) == 0


def _scalar_csl(e: Expr, v: str) -> str:
    if isinstance(e, Const): return repr(float(e.v))
    if isinstance(e, Acc): return f"{_mem(e.arr)}[{e.arr}_off + {_flat(e)}]"
    if isinstance(e, Call) and e.fn == "acc": return "acc"
    if isinstance(e, Call): return f"math.sqrt_f32({_scalar_csl(e.a, v)})"
    if e.op in ("min", "max"): return f"f{e.op}s({_scalar_csl(e.a, v)}, {_scalar_csl(e.b, v)})"     # scalar helpers (localgen emits them)
    return f"({_scalar_csl(e.a, v)} {e.op} {_scalar_csl(e.b, v)})"


# How a vector statement whose length depends on a loop variable (triangular loops) is emitted:
#   "set_dsd_length": one maximal DSD per (length bound, stride) cut down at runtime with @set_dsd_length  (compact;
#                     not yet compiled on the SDK as of 2026-11-24)
#   "switch":         a runtime switch over every possible length 1..maxlen, each branch using fixed-length DSDs only
#                     (the fallback: only builtins the SDK has always accepted; code size grows with the tile side)
DSD_LENGTH_MODE = "set_dsd_length"
# every DSD operand of a builtin call in its own local `var` (True, the hand-written kernels' form) or derived inline
# inside the call (False: the form that produced wrong results on CS-3 in batch 1, kept for the bisection packages)
MATERIALISE_OPERANDS = True
# "hoisted": the hand-written form (official csl-examples kernels) -- every DSD operand is built ONCE at the level
#            where its offset becomes known and advanced with one @increment_dsd_offset per loop iteration; identical
#            operands of a statement (dst == src) share one DSD.  "materialised": one fresh DSD per operand per
#            statement execution (the batch-1 v2 form; kept for A/B).
EMIT_FORM = "hoisted"
# fold a rectangular double loop into one mem4d_dsd operation per statement (the hand-written 2-D form of the
# Tungsten / official stencil kernels); the 1-D-per-row form is kept for A/B
VECTORISE_2D = True
# The form of every 2-D statement is a choice under the DSR budget (batch5, 2026-12-01).  The hardware backend keeps a
# function's DSD variables in DSRs: a mem1d_dsd costs one, a mem4d_dsd about four (pe_bench v2: four mem4d fail;
# the official 25-pt stencil: two mem4d + one fabin link; batch5 A: three or four mem4d in one @fmacs fail).
# A kernel's 2-D statements share the pooled slots (as many as the widest statement's distinct operands) and the
# file-level base DSDs (one per (rows, cols, strides)); 4 x (slots + bases) must stay within TILE_DSR_BUDGET.
# Statements are demoted to the 1-D row form, widest first, until it does.  TILE_DSR_BUDGET = 0 keeps every 2-D form.
DSR_MEM4D = 4
TILE_DSR_BUDGET = 14
# FLAT_2D (batch5 rev1 verdict, 2026-12-01): the appliance cslc rejected 3 mem4d objects in one statement (role 2.5D
# tile_trsmrt @fmovs(tm0, tm1) with the base), so a 2-D statement is emitted as ONE mem1d vector that runs from the
# first element of the rectangle to its last, length (rows - 1) * row stride + cols, inner stride 1.  For a block whose
# row stride equals its width the vector is exactly the block.  For a tile inside a halo frame the vector also sweeps
# the (stride - cols) halo cells between consecutive rows: the writes land in the destination frame's halo cells, which
# the next halo exchange overwrites before anything reads them, and the reads stay inside the frame.  A kernel allows
# that by K.flat_halo = True (stencil_eq sets it); a kernel without it keeps the mem4d form when the rows have a gap.
# The cost is (stride - cols) / stride extra element work (20% for an 8-wide tile in a 10-wide frame) against a mem4d
# form the hardware backend charges four DSRs per descriptor.
FLAT_2D = True
SPLIT3 = True              # dst = a op b -> dst = a; dst = dst op b (two mem4d slots instead of three)
# GEMM-family tile form (2026-12-02).  "row": one 1-D @fmacs per (row, k), the form whose per-instruction overhead the
# tile1 packages measured (v1_rowfmacs, 34.3 + n/0.498 each, m*k instructions).  "outer": per k one 2-D @fmuls of the
# column of A broadcast along c and the row of B broadcast along r (zero-stride mem4d) into a tile-level scratch, then one
# flat @fadds/@fsubs into C (v2_outer, 2 x (13.6 + m*n/1.141), 2*k instructions).  The scratch is the file-scope array
# SCRATCH_ARRAY, declared once per PE program through the Decls of the kernels (localgen.Decls).  DSR use of the @fmuls:
# one flat mem1d + two mem4d (OUTER_DSR), the count of the official 25-point stencil (two mem4d + one fabric DSD).
GEMM_FORM = __import__("os").environ.get("WL_GEMM_FORM", "outer")     # A/B packages: WL_GEMM_FORM=row
SCRATCH_ARRAY = "tile_tmp"
OUTER_DSR = 1 + 2 * DSR_MEM4D
_SCRATCH: set = set()


def _mem(arr: str) -> str:
    """the CSL array an IR array lives in: the PE store, or the tile scratch for a kernel's scratch arrays"""
    return SCRATCH_ARRAY if arr in _SCRATCH else "store"


def _m4expr(mem: str, s2: int, s1: int) -> str:
    """tensor_access of a mem4d base; a zero stride (broadcast) drops its term"""
    terms = ([f"r * {s2}"] if s2 else []) + ([f"c * {s1}"] if s1 else [])
    return f"{mem}[{' + '.join(terms) or '0'}]"


def _sfx(arr: str) -> str: return "" if _mem(arr) == "store" else "_" + _mem(arr)


def _bcast_scalars(x: "Assign", I: "Loop", L: "Loop"):
    """the scalar operands of x vectorised along I that move with the outer variable L: in a 2-D (I, L) operation they
    are vectors broadcast along I (an outer-product operand)"""
    b, srcs, scal, c = _shape(x, I.var)
    return [s_ for s_ in scal if isinstance(s_, Acc) and _depends(s_, L.var)]


def _bcast_ok(x: "Assign", I: "Loop", L: "Loop") -> bool:
    """a 2-D statement may carry broadcast operands only as @fmuls(dst, vec, bcast): @fmacs has no third DSD source"""
    bc = _bcast_scalars(x, I, L)
    if not bc: return True
    b, srcs, scal, c = _shape(x, I.var)
    return b == "fmuls" and len(srcs) == 1 and len(scal) == 1 and len(bc) == 1


def _register_scratch(d, words: int):
    old = d.items.get(SCRATCH_ARRAY)
    n = int(re.search(r"\[(\d+)\]", old).group(1)) if old else 0
    d.items[SCRATCH_ARRAY] = f"var {SCRATCH_ARRAY} = @zeros([{max(n, words)}]f32);"


def _operand_keys(x: "Assign", I: "Loop"):
    """distinct DSD operands of a vector statement (dst == src share one DSD)"""
    b, srcs, scal, c = _shape(x, I.var)
    return {(a.arr, tuple(str(i) for i in a.idx)) for a in [x.target] + list(srcs)}


def _splittable(x: "Assign", I: "Loop") -> bool:
    """dst = a op b with three distinct operands (op in + - *) can run as dst = a; dst = dst op b: two slots"""
    b, srcs, scal, c = _shape(x, I.var)
    keys = _operand_keys(x, I)
    return SPLIT3 and b in ("fadds", "fsubs", "fmuls") and len(srcs) == 2 and len(keys) == 3


def _slots(x: "Assign", I: "Loop") -> int:
    return 2 if _splittable(x, I) else len(_operand_keys(x, I))


def _choose_2d(ist, I: "Loop", L: "Loop"):
    """{id(stmt): True if it keeps the 2-D (mem4d) form} under TILE_DSR_BUDGET.  The budget counts the kernel's
    function-level DSD variables: 4 per mem4d slot and base, 1 per mem1d slot and base of the demoted statements."""
    keep = {id(x): True for x in ist}
    if not TILE_DSR_BUDGET: return keep
    outer = [x for x in ist if _bcast_scalars(x, I, L)]
    if outer and len(outer) == len(ist): return keep             # one flat dst + two broadcast mem4d: OUTER_DSR <= budget
    def need():
        kept = [x for x in ist if keep[id(x)]]; dem = [x for x in ist if not keep[id(x)]]
        n = 0
        if kept:
            slots = max(_slots(x, I) for x in kept)
            bases = {(str(L.hi - L.lo), str(I.hi - I.lo), _STRIDES.get(a.arr)) for x in kept for a in [x.target] + list(_shape(x, I.var)[1])}
            n += DSR_MEM4D * (slots + len(bases))
        if dem:
            slots1 = max(len(_operand_keys(x, I)) for x in dem)
            bases1 = {(str(I.hi - I.lo), _STRIDES.get(a.arr)) for x in dem for a in [x.target] + list(_shape(x, I.var)[1])}
            n += slots1 + len(bases1)
        return n
    while need() > TILE_DSR_BUDGET:
        kept = [x for x in ist if keep[id(x)]]
        if not kept: break
        widest = max(kept, key=lambda x: (_slots(x, I), ist.index(x)))
        keep[id(widest)] = False
    return keep
_STRIDES: Dict[str, Tuple[int, ...]] = {}       # set by emit(): array -> element strides per index
_DIMS: Dict[str, int] = {}                        # set by emit(): dim name -> value (substituted in emitted code)


def _flat(a: Acc) -> str:
    """flattened offset expression of an access (loop variables are CSL i16 vars of the same name)"""
    parts = [i.scale(s).csl() for i, s in zip(a.idx, _STRIDES[a.arr]) if not (i.is_const() and i.k == 0) or True]
    return " + ".join(f"({p})" for p in parts)


# ------------------------------------------------------------------------------------------ CSL emission
# batch4b (2026-12-01, SS<=16 on the appliance cslc for every stencil-equation package): a straight-line update with
# 27-75 DSD expressions in ONE function fails to compile although only three pooled DSD vars are live; the backend
# appears to keep a DSR per DSD expression of a function.  stencil5 (17 expressions in one function) compiled.
# A function whose emitted text holds more than SPLIT_DSD_EXPRS DSD expressions is split at its top-level
# statements into helper functions  fn tile_<name>_p<k>(<same args>)  that the main function calls in order; every
# helper rebuilds its DSDs from the file-scope bases and the argument offsets, so the split changes no value.
SPLIT_DSD_EXPRS = 0        # off since 2026-12-01: the SS<=16 failures were DSR cost per DSD kind, not expressions per function
_DSD_EXPR = re.compile(r"@(?:get_dsd|increment_dsd_offset|set_dsd_length)\(")


def emit(K: Kernel, strides: Dict[str, Tuple[int, ...]], d, dims: Dict[str, int] = None) -> Tuple[str, Dict]:
    """CSL function  fn tile_<name>(<arr>_off: i16, ...) void  with DSD declarations added to `d` (localgen.Decls).
    strides: element strides per array index (row-major b x b tile: (b, 1))."""
    global _STRIDES, _DIMS, _FORM_OVERRIDE, _SCRATCH; _STRIDES = dict(strides)
    _STRIDES.update({t: ((sh[1], 1) if len(sh) == 2 else (1,)) for t, sh in getattr(K, "tmp", {}).items()})
    _SCRATCH = set(getattr(K, "tmp", {}))
    if _SCRATCH: _register_scratch(d, max(int(np.prod(sh)) for sh in K.tmp.values()))
    dims = dict(K.dims, **(dims or {})); _DIMS = dims
    form = choose_form(K, dims); _FORM_OVERRIDE = form
    try: body, report = vectorise(K)
    finally: _FORM_OVERRIDE = None
    report["form"] = form; report["cost_vector"] = cost_form(K, "vector", dims); report["cost_scalar"] = cost_form(K, "scalar", dims)
    text, report = _emit_one(K, body, report, d, dims, K.name)
    if SPLIT_DSD_EXPRS and len(body) > 1 and len(_DSD_EXPR.findall(text)) > SPLIT_DSD_EXPRS:
        groups: List[List[Node]] = []; cur: List[Node] = []; cur_n = 0
        for n in body:
            t_n, _ = _emit_one(K, [n], dict(report), d, dims, K.name)
            k = len(_DSD_EXPR.findall(t_n))
            if cur and cur_n + k > SPLIT_DSD_EXPRS: groups.append(cur); cur = []; cur_n = 0
            cur.append(n); cur_n += k
        if cur: groups.append(cur)
        parts = []; calls = []
        args = ", ".join(f"{a}_q: i16" if a in getattr(K, "streams", {}) else f"{a}_off: i16" for a in K.args())
        argv = ", ".join(f"{a}_q" if a in getattr(K, "streams", {}) else f"{a}_off" for a in K.args())
        for gi, g in enumerate(groups):
            t_g, report = _emit_one(K, g, report, d, dims, f"{K.name}_p{gi}"); parts.append(t_g)
            calls.append(f"    tile_{K.name}_p{gi}({argv});")
        report["split_parts"] = len(groups)
        text = "\n".join(parts) + f"\nfn tile_{K.name}({args}) void {{\n" + "\n".join(calls) + "\n}"
    return text, report


def _emit_one(K: Kernel, body, report, d, dims, name: str) -> Tuple[str, Dict]:
    if EMIT_FORM == "hoisted" and DSD_LENGTH_MODE == "set_dsd_length":
        return _emit_hoisted(K, body, report, d, dims, name)
    lines: List[str] = []
    def ind(n): return "    " * (n + 1)
    def emit_nodes(nodes, depth):
        for n in nodes:
            if isinstance(n, Loop):
                # own block: the same loop variable name may be declared by several loops of one function
                lines.append(f"{ind(depth)}{{ var {n.var}: i16 = {n.lo.csl()};")
                lines.append(f"{ind(depth)}while ({n.var} < {n.hi.csl()}) : ({n.var} += 1) {{")
                emit_nodes(n.body, depth + 1); lines.append(f"{ind(depth)}}} }}")
            elif isinstance(n, Assign):
                lines.append(f"{ind(depth)}{_mem(n.target.arr)}[{n.target.arr}_off + {_flat(n.target)}] = {_scalar_csl(n.expr, '')};")
            else:
                emit_vec(n, depth)
    def vec_length(vs: VecStmt) -> Aff:
        return Aff({v_: x for v_, x in vs.length.c.items() if v_ not in dims}, vs.length.k + sum(x * dims[v_] for v_, x in vs.length.c.items() if v_ in dims))
    def vec_length2(vs: VecStmt) -> Aff:
        return Aff({v_: x for v_, x in vs.length2.c.items() if v_ not in dims}, vs.length2.k + sum(x * dims[v_] for v_, x in vs.length2.c.items() if v_ in dims))
    streams = getattr(K, "streams", {})
    def dsd_of(a: Acc, vs: VecStmt, fixed: int = None) -> str:
        """fixed: emit a fixed-length DSD of that length (the switch fallback); otherwise the length is the
        statement's, constant or cut down at runtime with @set_dsd_length"""
        if a.arr in streams:                                     # fabric operand: the input queue's DSD, lengthened
            n = fixed if fixed is not None else (int(vec_length(vs).k) if vec_length(vs).is_const() else None)
            return f"@set_dsd_length(fs_{a.arr}, {n if n is not None else '@as(u16, ' + vec_length(vs).csl() + ')'})"
        v = vs.v; stride = int(sum(i.coeff(v) * s for i, s in zip(a.idx, _STRIDES[a.arr])))
        if vs.v2 is not None:                                   # 2-D operation: mem4d base, both lower bounds folded
            stride2 = int(sum(i.coeff(vs.v2) * s for i, s in zip(a.idx, _STRIDES[a.arr])))
            base2 = " + ".join(f"({((i.without(v) + vs.lo.scale(i.coeff(v))).without(vs.v2) + vs.lo2.scale(i.coeff(vs.v2))).scale(s).csl()})" for i, s in zip(a.idx, _STRIDES[a.arr]))
            n2 = int(vec_length2(vs).k); n1 = int(vec_length(vs).k)
            return f"@increment_dsd_offset({d.mem4d(f'dsd2_{n2}x{n1}_s{stride2}_{stride}{_sfx(a.arr)}', n2, n1, _m4expr(_mem(a.arr), stride2, stride))}, {a.arr}_off + {base2}, f32)"
        base = " + ".join(f"({(i.without(v) + vs.lo.scale(i.coeff(v))).scale(s).csl()})" for i, s in zip(a.idx, _STRIDES[a.arr]))
        length = vec_length(vs)
        if fixed is not None:
            return f"@increment_dsd_offset({d.vec(fixed, stride, _mem(a.arr))}, {a.arr}_off + {base}, f32)"
        if length.is_const():
            return f"@increment_dsd_offset({d.vec(int(length.k), stride, _mem(a.arr))}, {a.arr}_off + {base}, f32)"
        # runtime length: a maximal declared DSD cut down with @set_dsd_length
        maxlen = _maxlen(length, dims)
        return f"@set_dsd_length(@increment_dsd_offset({d.vec(maxlen, stride, _mem(a.arr))}, {a.arr}_off + {base}, f32), @as(u16, {length.csl()}))"
    def vec_stmt(vs: VecStmt, fixed: int = None) -> str:
        """one builtin call.  Every DSD operand is first materialised in its own local `var` (the form of the
        hand-written kernels that run on CS-3); deriving two operands inline from the same file-scope DSD inside
        one call produced wrong results on the 2026-05 hardware backend (batch 1, 2026-11-25: the tile kernels
        landed only their first DSD op) -- a materialisation/aliasing issue of the backend, worked around here."""
        tmps = []
        def dsd(a):
            if not MATERIALISE_OPERANDS: return dsd_of(a, vs, fixed)
            tmps.append(f"var d{len(tmps)} = {dsd_of(a, vs, fixed)};"); return f"d{len(tmps) - 1}"
        dst = dsd(vs.dst)
        if vs.builtin == "fmovs":
            src = dsd(vs.srcs[0]) if vs.srcs else vs.scalars[0]
            call = f"@fmovs({dst}, {src});"
        elif vs.builtin in ("fadds", "fsubs"):
            if len(vs.srcs) == 2: call = f"@{vs.builtin}({dst}, {dsd(vs.srcs[0])}, {dsd(vs.srcs[1])});"
            else: call = f"@{vs.builtin}({dst}, {dsd(vs.srcs[0])}, {vs.scalars[0]});"
        elif vs.builtin == "fmuls":
            call = f"@fmuls({dst}, {dsd(vs.srcs[0])}, {dsd(vs.srcs[1]) if len(vs.srcs) == 2 else vs.scalars[0]});"
        elif vs.builtin == "fdivs":
            call = f"@fmuls({dst}, {dsd(vs.srcs[0])}, 1.0 / {vs.scalars[0]});"
        elif vs.builtin == "fmacs":
            coef = vs.scalars[0] if vs.const == 1.0 else f"-{vs.scalars[0]}"
            call = f"@fmacs({dst}, {dsd(vs.srcs[0])}, {dsd(vs.srcs[1])}, {coef});"
        elif vs.builtin == "fmaxs": call = f"@fmaxs({dst}, {dsd(vs.srcs[0])}, {vs.scalars[0]});"
        elif vs.builtin == "fmins": call = f"@fnegs({dst}, {dsd(vs.srcs[0])}); @fmaxs({dst}, {dst}, -({vs.scalars[0]})); @fnegs({dst}, {dst});"
        else: raise ValueError(vs.builtin)
        return ("{ " + " ".join(tmps) + " " + call + " }") if tmps else call
    def emit_vec(vs: VecStmt, depth):
        length = vec_length(vs)
        if length.is_const() or DSD_LENGTH_MODE == "set_dsd_length":
            lines.append(f"{ind(depth)}{vec_stmt(vs)}"); return
        # fallback: one branch per possible runtime length, fixed-length DSDs only
        maxlen = _maxlen(length, dims); report["switched_lengths"] = report.get("switched_lengths", 0) + 1
        lines.append(f"{ind(depth)}switch ({length.csl()}) {{")
        for n in range(1, maxlen + 1):
            lines.append(f"{ind(depth + 1)}{n} => {{ {vec_stmt(vs, fixed=n)} }},")
        lines.append(f"{ind(depth + 1)}else => {{}},")
        lines.append(f"{ind(depth)}}}")
    emit_nodes(body, 0)
    args = ", ".join(f"{a}_q: i16" if a in streams else f"{a}_off: i16" for a in K.args())
    head = []
    for a in streams:        # the queue of a stream argument is a runtime value: select its fabric DSD once
        head.append(f"    var fs_{a} = fin2;")
        head.append(f"    switch ({a}_q) {{ " + " ".join(f"{q} => {{ fs_{a} = fin{q}; }}," for q in range(3, 8)) + " else => {} }")
    head = [f"    const {t}_off: i16 = 0;" for t in getattr(K, "tmp", {})] + head
    text = f"fn tile_{name}({args}) void {{\n" + "\n".join(head + lines) + "\n}"
    return text, report


def _emit_hoisted(K: Kernel, body, report, d, dims, name: str = None) -> Tuple[str, Dict]:
    """hand-written form.  For an operand of a vector statement nested in scalar loops L1..Lk the flattened
    offset is  arr_off + C0 + sum_l c_l * v_l  (c_l integer, C0 comptime after dims substitution).  Emitted as
        fn top:          var dN   = @increment_dsd_offset(base, arr_off + C0, f32)
        entering L_l:    var dN_l = @increment_dsd_offset(dN_{l-1}, c_l * lo_l, f32)      (skipped when c_l == 0)
        end of L_l body: dN_l = @increment_dsd_offset(dN_l, c_l, f32)
        at the call:     dN_k = @set_dsd_length(dN_k, len)  only when the length depends on loop variables
    so a loop iteration costs one DSD increment per operand instead of a full construction."""
    lines: List[str] = []
    streams = getattr(K, "streams", {})
    def ind(n): return "    " * (n + 1)
    def vec_length(vs: VecStmt) -> Aff:
        return Aff({v_: x for v_, x in vs.length.c.items() if v_ not in dims}, vs.length.k + sum(x * dims[v_] for v_, x in vs.length.c.items() if v_ in dims))
    def vec_length2(vs: VecStmt) -> Aff:
        return Aff({v_: x for v_, x in vs.length2.c.items() if v_ not in dims}, vs.length2.k + sum(x * dims[v_] for v_, x in vs.length2.c.items() if v_ in dims))
    counter = [0]
    def _flat_ok(a: Acc, vs: VecStmt) -> bool:
        """unit inner stride, and either no gap between rows or a kernel that declares the gap cells dead"""
        st = int(sum(i.coeff(vs.v) * s for i, s in zip(a.idx, _STRIDES[a.arr])))
        st2 = int(sum(i.coeff(vs.v2) * s for i, s in zip(a.idx, _STRIDES[a.arr])))
        cols = int(vec_length(vs).k) if vec_length(vs).is_const() else -1
        return st == 1 and cols > 0 and st2 >= cols and (st2 == cols or getattr(K, "flat_halo", False))
    def _zero_stride(a: Acc, vs: VecStmt) -> bool:
        if a.arr in streams: return False
        st = int(sum(i.coeff(vs.v) * s_ for i, s_ in zip(a.idx, _STRIDES[a.arr])))
        st2 = int(sum(i.coeff(vs.v2) * s_ for i, s_ in zip(a.idx, _STRIDES[a.arr])))
        return st == 0 or st2 == 0
    top: List[str] = []                                   # level-0 declarations
    tail: List[str] = []                                  # restores of in-place file-scope bases, at the function's end
    inplace_bases: set = set()
    inplace_ok = getattr(d, "kw", "var") == "var"         # a const file-scope DSD (simulator style) cannot be advanced
    pool: Dict[str, str] = {}                             # pooled transient DSD slots (declared once, reassigned per statement)
    slot_holds: Dict[str, Tuple[str, int]] = {}            # slot -> (expression it holds, loop depth it was set at)
    families: Dict[Tuple, "Operand"] = {}                 # loop-dependent DSD families shared across statements
    class Operand:
        def __init__(self, a: Acc, vs: VecStmt, loops: List[Loop], flat_form: bool = False, inplace: bool = False):
            v = vs.v
            self.a = a; self.stream = a.arr in streams; self.inplace = False
            if self.stream: return
            self.stride = int(sum(i.coeff(v) * s for i, s in zip(a.idx, _STRIDES[a.arr])))
            self.two_d = vs.v2 is not None
            if self.two_d:                                     # outer vector variable: its stride and the folded lower bound
                self.stride2 = int(sum(i.coeff(vs.v2) * s for i, s in zip(a.idx, _STRIDES[a.arr])))
                self.len2 = int(vec_length2(vs).k)
            flat = Aff()
            for i, s_ in zip(a.idx, _STRIDES[a.arr]):
                term = i.without(v) + vs.lo.scale(i.coeff(v))
                if self.two_d: term = term.without(vs.v2) + vs.lo2.scale(i.coeff(vs.v2))
                flat = flat + term.scale(s_)
            self.c = {L.var: int(flat.coeff(L.var)) for L in loops}
            self.C0 = Aff({u: x for u, x in flat.c.items() if u not in self.c}, flat.k)      # dims + constant
            # fold the constant part of every loop's lower bound into C0 so the level-0 DSD never sits below the
            # array (u(i-1, j) under i >= 1 would otherwise start at u_off - cols); the loop entry adds only the
            # outer-variable part of the bound
            for L in loops: self.C0 = self.C0 + Aff({}, self.c[L.var] * (L.lo.k + sum(x * dims[u] for u, x in L.lo.c.items() if u in dims)))
            length = vec_length(vs); self.varlen = (not length.is_const()) and not self.two_d
            self.maxlen = _maxlen(length, dims) if self.varlen else int(length.k)
            counter[0] += 1; self.id = counter[0]
            self.names: Dict[str, str] = {}                 # loop var -> dsd var name live inside that loop
            name = f"d{self.id}"
            self.flat = self.two_d and flat_form                # (the local `flat` above is the folded offset, not the switch)
            mem = _mem(a.arr)
            if self.flat:                                      # one mem1d vector over the whole rectangle (FLAT_2D)
                base = d.vec((self.len2 - 1) * self.stride2 + self.maxlen, 1, mem)
            elif self.two_d:
                base = d.mem4d(f"dsd2_{self.len2}x{self.maxlen}_s{self.stride2}_{self.stride}{_sfx(a.arr)}", self.len2, self.maxlen, _m4expr(mem, self.stride2, self.stride))
            else: base = d.vec(self.maxlen, self.stride, mem)
            self.base = base; self.expr = f"@increment_dsd_offset({base}, {a.arr}_off + ({self.C0.csl()}), f32)"
            # batch-2b bug #8 (DSR file of 16): an operand with no loop dependence used to get a function-level DSD of
            # its own, so a 9-point stencil update held 18 live DSDs.  Such operands are TRANSIENT: they borrow one of
            # three pooled slots per DSD kind (t{kind}{0..2}) assigned right before the statement that uses them.
            self.transient = all(c == 0 for c in self.c.values())
            self.kind = "m" if (self.two_d and not self.flat) else "v"
            self.delta = None
            # loop-dependent operands that differ only by a constant offset (the nine shifted reads of a stencil row)
            # share one DSD family; the member adds its offset at the use (@increment_dsd_offset is a value there),
            # so a 9-point 1-D update holds 2 families instead of 18 DSDs (bug #8, DSR file of 16)
            key = (a.arr, tuple(L.var for L in loops), tuple(sorted(self.c.items())), self.stride, self.maxlen, self.two_d,
                   getattr(self, "stride2", None), getattr(self, "len2", None), self.varlen)
            if not self.transient and key in families:
                fam = families[key]; d_ = self.C0 + fam.C0.scale(-1)
                self.names = fam.names; self.top = fam.top; self.loops = loops
                self.delta = None if (d_.is_const() and d_.k == 0) else d_
                return
            # in-place broadcast operand (2026-12-02): the file-scope mem4d base itself is advanced and restored, so the
            # function holds ONE mem4d object for it instead of the base plus a derived local (csl_lint L9 counts both)
            moving = [L for L in loops if self.c[L.var] != 0]
            trips_const = all((L.hi - L.lo).is_const() or all(u in dims for u in (L.hi - L.lo).c) for L in moving)
            if inplace and self.two_d and not self.flat and not self.transient and len(moving) == 1 and trips_const \
                    and base not in inplace_bases:
                inplace_bases.add(base); self.inplace = True; families[key] = self
                Lm = moving[0]; tr = Lm.hi - Lm.lo; trip = int(tr.k + sum(x * dims[u] for u, x in tr.c.items()))
                top.append(f"    {base} = @increment_dsd_offset({base}, {a.arr}_off + ({self.C0.csl()}), f32);")
                tail.append(f"    {base} = @increment_dsd_offset({base}, -({a.arr}_off + ({self.C0.csl()}) + {self.c[Lm.var] * trip}), f32);")
                self.names = {L.var: base for L in loops}; self.top = base; self.loops = loops
                return
            if not self.transient: families[key] = self; top.append(f"    var {name} = {self.expr};")
            prev = name
            for L in loops:
                if self.c[L.var] != 0:
                    prev = f"d{self.id}_{L.var}"
                self.names[L.var] = prev
            self.top = name; self.loops = loops
        def name_at(self, loops):                            # the live name at the innermost level
            return self.names[loops[-1].var] if loops else self.top
    # pre-pass: build operands (fills `top` in program order)
    ops: Dict[int, List[Tuple[Acc, Operand]]] = {}
    def prepass(nodes, loops):
        for n in nodes:
            if isinstance(n, Loop): prepass(n.body, loops + [n])
            elif isinstance(n, VecStmt):
                seen: Dict[Tuple, Operand] = {}
                lst = []
                flat = FLAT_2D and n.v2 is not None and all(a.arr in streams or _flat_ok(a, n) for a in [n.dst] + list(n.srcs))
                outer = n.v2 is not None and any(_zero_stride(a, n) for a in n.srcs)
                for a in [n.dst] + list(n.srcs):
                    key = (a.arr, tuple(str(i) for i in a.idx))
                    # outer-product statement: each operand on its own -- the contiguous ones flat (mem1d), the broadcast
                    # ones mem4d -- so the @fmuls holds two mem4d and not three
                    f_ = (FLAT_2D and (a.arr in streams or _flat_ok(a, n))) if outer else flat
                    if key not in seen: seen[key] = Operand(a, n, loops, f_, inplace=outer and inplace_ok and not f_ and _zero_stride(a, n))
                    lst.append((a, seen[key]))
                ops[id(n)] = lst
    prepass(body, [])
    def operands_under(nodes):
        out = []
        for n in nodes:
            if isinstance(n, Loop): out += operands_under(n.body)
            elif isinstance(n, VecStmt): out += [o for _, o in ops[id(n)] if not o.stream]
        return out
    def emit_nodes(nodes, loops, depth):
        nodes = _accumulate(nodes)
        for n in nodes:
            if isinstance(n, Loop):
                inner = loops + [n]
                lines.append(f"{ind(depth)}{{ var {n.var}: i16 = {n.lo.csl()};")
                decl = []; seen_names = set()
                for o in operands_under(n.body):
                    c = o.c.get(n.var, 0)
                    nm = o.names[n.var]
                    if c == 0 or nm in seen_names: continue
                    seen_names.add(nm)
                    if o.inplace: continue                                # advanced in place: no per-loop copy
                    prev = o.names[loops[-1].var] if loops else o.top
                    lo = Aff({u: x for u, x in n.lo.c.items() if u not in dims}).scale(c)        # outer-variable part only
                    decl.append(f"{ind(depth)}var {nm} = {prev};" if (lo.is_const() and lo.k == 0) else f"{ind(depth)}var {nm} = @increment_dsd_offset({prev}, {lo.csl()}, f32);")
                lines.extend(decl)
                lines.append(f"{ind(depth)}while ({n.var} < {n.hi.csl()}) : ({n.var} += 1) {{")
                emit_nodes(n.body, inner, depth + 1)
                for nm in sorted(seen_names):              # sorted: reproducible text (the set order follows the string hash seed)
                    o = next(o for o in operands_under(n.body) if o.names[n.var] == nm)
                    lines.append(f"{ind(depth + 1)}{nm} = @increment_dsd_offset({nm}, {o.c[n.var]}, f32);")
                lines.append(f"{ind(depth)}}} }}")
            elif isinstance(n, Assign):
                lines.append(f"{ind(depth)}{_mem(n.target.arr)}[{n.target.arr}_off + {_flat(n.target)}] = {_scalar_csl(n.expr, '')};")
            elif isinstance(n, AccChain):              # scalar form: a chain of updates of one element kept in a register
                lines.append(f"{ind(depth)}{{ var acc: f32 = {_scalar_csl(n.first, '')};")
                for e in n.rest: lines.append(f"{ind(depth)}acc = {_scalar_csl(_subst_target(e, n.target), '')};")
                lines.append(f"{ind(depth)}{_mem(n.target.arr)}[{n.target.arr}_off + {_flat(n.target)}] = acc; }}")
            else:
                vs = n; length = vec_length(vs); lengthened = set()
                slot_of: Dict[int, str] = {}
                # distinct transient operands of the statement, each one slot (dst == src is ONE operand; until 2026-12-01
                # the duplicate took a second slot, so a @fmacs held three mem4d slots instead of two)
                distinct_ = list({id(x[1]): x[1] for x in ops[id(vs)] if not x[1].stream and x[1].transient}.values())
                # slot choice (2026-12-02): an operand keeps the slot that already holds it, so a loop body that alternates
                # two statements over the same transient (the outer-product T) does not rebuild it in a different slot
                used_ = set()
                for o_ in distinct_:
                    pref = next((nm for nm, (ex_, _) in slot_holds.items() if nm.startswith(f"t{o_.kind}") and ex_ == o_.expr and nm not in used_), None)
                    if pref: slot_of[id(o_)] = pref; used_.add(pref)
                for o_ in distinct_:
                    if id(o_) in slot_of: continue
                    k_ = 0
                    while f"t{o_.kind}{k_}" in used_: k_ += 1
                    slot_of[id(o_)] = f"t{o_.kind}{k_}"; used_.add(slot_of[id(o_)])
                for o_ in distinct_:
                    nm_ = slot_of[id(o_)]
                    # a slot first declared inside a loop is rebuilt at its use: the declaration's value does not survive
                    # the next iteration once a later statement of the body reassigns the slot (2026-12-02)
                    if nm_ not in pool:
                        pool[nm_] = f"    var {nm_} = {o_.expr};"; top.append(pool[nm_])
                        if depth == 0: slot_holds[nm_] = (o_.expr, depth)
                    # a slot already holding this expression (same statement-level, nothing between) is not rebuilt:
                    # the accumulator of a 9-term stencil chain is built once instead of nine times (2026-12-01)
                    if slot_holds.get(nm_) != (o_.expr, depth):
                        lines.append(f"{ind(depth)}{nm_} = {o_.expr};"); slot_holds[nm_] = (o_.expr, depth)
                def dsd(a):
                    o = dict((id(x), y) for x, y in ops[id(vs)])[id(a)]
                    if o.stream:
                        return f"@set_dsd_length(fs_{a.arr}, @as(u16, {length.csl()}))"
                    nm = slot_of.get(id(o)) or o.name_at(loops)
                    if o.varlen and nm not in lengthened:
                        lengthened.add(nm); lines.append(f"{ind(depth)}{nm} = @set_dsd_length({nm}, @as(u16, {length.csl()}));"); slot_holds.pop(nm, None)
                    if o.delta is not None: return f"@increment_dsd_offset({nm}, {o.delta.csl()}, f32)"
                    return nm
                dst = dsd(vs.dst)
                if vs.builtin == "fmovs":
                    src = dsd(vs.srcs[0]) if vs.srcs else vs.scalars[0]; call = f"@fmovs({dst}, {src});"
                elif vs.builtin in ("fadds", "fsubs"):
                    call = f"@{vs.builtin}({dst}, {dsd(vs.srcs[0])}, {dsd(vs.srcs[1]) if len(vs.srcs) == 2 else vs.scalars[0]});"
                elif vs.builtin == "fmuls": call = f"@fmuls({dst}, {dsd(vs.srcs[0])}, {dsd(vs.srcs[1]) if len(vs.srcs) == 2 else vs.scalars[0]});"
                elif vs.builtin == "fdivs": call = f"@fmuls({dst}, {dsd(vs.srcs[0])}, 1.0 / {vs.scalars[0]});"
                elif vs.builtin == "fmacs":
                    coef = vs.scalars[0] if vs.const == 1.0 else f"-{vs.scalars[0]}"
                    call = f"@fmacs({dst}, {dsd(vs.srcs[0])}, {dsd(vs.srcs[1])}, {coef});"
                elif vs.builtin == "fmaxs": call = f"@fmaxs({dst}, {dsd(vs.srcs[0])}, {vs.scalars[0]});"
                elif vs.builtin == "fmins": call = f"@fnegs({dst}, {dsd(vs.srcs[0])}); @fmaxs({dst}, {dst}, -({vs.scalars[0]})); @fnegs({dst}, {dst});"
                else: raise ValueError(vs.builtin)
                lines.append(f"{ind(depth)}{call}")
    emit_nodes(body, [], 0)
    lines.extend(tail)
    args = ", ".join(f"{a}_q: i16" if a in streams else f"{a}_off: i16" for a in K.args())
    head = []
    for a in streams:
        head.append(f"    var fs_{a} = fin2;")
        head.append(f"    switch ({a}_q) {{ " + " ".join(f"{q} => {{ fs_{a} = fin{q}; }}," for q in range(3, 8)) + " else => {} }")
    report["dsd_builds"] = len(top)
    head = [f"    const {t}_off: i16 = 0;" for t in getattr(K, "tmp", {})] + head
    text = f"fn tile_{name or K.name}({args}) void {{\n" + "\n".join(head + top + lines) + "\n}"
    return text, report


def _maxlen(length: Aff, dims: Dict[str, int]) -> int:
    """upper bound of a vector length: loop variables in [0, dim) -> substitute 0 / dim-1 by sign; dims by value"""
    tot = length.k
    for v, x in length.c.items():
        if v in dims: tot += x * dims[v]
        else: tot += x * (max(dims.values()) - 1 if x > 0 else 0)
    return int(max(1, tot))


# ------------------------------------------------------------------------------------------ interpreter + cost
def interpret(K: Kernel, arrays: Dict[str, "np.ndarray"], dims: Dict[str, int] = None):
    """execute the scalar IR in place on numpy arrays (the reference semantics of every kernel)"""
    import numpy as np
    env = dict(K.dims, **(dims or {}))
    if getattr(K, "tmp", None):
        arrays = dict(arrays); arrays.update({t: np.zeros(sh, np.float32) for t, sh in K.tmp.items() if t not in arrays})
    def ev(e, env):
        if isinstance(e, Const): return np.float32(e.v)
        if isinstance(e, Acc): return arrays[e.arr][tuple(int(round(i.subst(env))) for i in e.idx)]
        if isinstance(e, Call): return np.float32(math.sqrt(float(ev(e.a, env))))
        a, b = ev(e.a, env), ev(e.b, env)
        if e.op == "min": return np.float32(min(a, b))
        if e.op == "max": return np.float32(max(a, b))
        return np.float32(a + b if e.op == "+" else a - b if e.op == "-" else a * b if e.op == "*" else a / b)
    def run(nodes, env):
        for n in nodes:
            if isinstance(n, Assign):
                arrays[n.target.arr][tuple(int(round(i.subst(env))) for i in n.target.idx)] = ev(n.expr, env)
            else:
                lo, hi = int(round(n.lo.subst(env))), int(round(n.hi.subst(env)))
                for x in range(lo, hi):
                    env2 = dict(env); env2[n.var] = x; run(n.body, env2)
    run(K.body, env)


def _nterms(e) -> int:
    """arithmetic nodes of an expression (the scalar path pays per term)"""
    if isinstance(e, Bin): return 1 + _nterms(e.a) + _nterms(e.b)
    if isinstance(e, Call): return 1 + _nterms(e.a)
    return 0


def cost_form(K: Kernel, form: str, dims: Dict[str, int] = None) -> float:
    global _FORM_OVERRIDE
    _FORM_OVERRIDE = form
    try: return cost(K, dims)["cycles"]
    finally: _FORM_OVERRIDE = None


def choose_form(K: Kernel, dims: Dict[str, int] = None) -> str:
    """KERNEL_FORM == "auto": the cheaper of vector and scalar under cost(); a kernel with streams stays vector"""
    if KERNEL_FORM != "auto": return KERNEL_FORM
    if getattr(K, "streams", None): return "vector"
    cv, cs = cost_form(K, "vector", dims), cost_form(K, "scalar", dims)
    return "scalar" if cs < cv else "vector"


def cost(K: Kernel, dims: Dict[str, int] = None) -> Dict:
    """cycles under the pe_model constants: vector statements O_DSD + len/RATE, scalar statements O_SCALAR
    (TILE_COST == "measured": 1-D vector statements O_DSD_1D + len/RATE_1D, + O_SQRT per sqrt, + O_CALL per call)"""
    global _FORM_OVERRIDE
    if _FORM_OVERRIDE is None and KERNEL_FORM == "auto" and not getattr(K, "streams", None):
        # price the form the emitter will choose (2026-12-05: "auto" priced every kernel as vector)
        f_ = choose_form(K, dims); _FORM_OVERRIDE = f_
        try: return cost(K, dims)
        finally: _FORM_OVERRIDE = None
    env0 = dict(K.dims, **(dims or {}))
    global _STRIDES, _DIMS
    global _SCRATCH
    # the kernel's own row-major strides when its shapes are known (2026-12-02: the stale strides of the last emit() or
    # the b-guess priced a GEMM tile without "b" in its dims with strides (1, 1), which only the 2-D forms notice)
    if getattr(K, "shapes", None): _STRIDES = dict(_STRIDES, **strides_of(K))
    elif any(a not in _STRIDES for a in K.arrays): _STRIDES = dict(_STRIDES, **{a: (env0.get("b", 1), 1) for a in K.arrays})
    _STRIDES = dict(_STRIDES, **{t: ((sh[1], 1) if len(sh) == 2 else (1,)) for t, sh in getattr(K, "tmp", {}).items()})
    _SCRATCH = set(getattr(K, "tmp", {}))
    _DIMS = env0
    body, report = vectorise(K)
    total = 0.0
    def run(nodes, env):
        nonlocal total
        for n in _accumulate(nodes):
            if isinstance(n, Loop):
                lo, hi = n.lo.subst(env), n.hi.subst(env)
                for x in range(int(lo), int(hi)):
                    e2 = dict(env); e2[n.var] = x; total += O_LOOP; run(n.body, e2)
            elif isinstance(n, Assign):
                total += O_SCALAR + O_TERM * max(0, _nterms(n.expr) - 1)
                if measured: total += O_SQRT * _nsqrt(n.expr)
            elif isinstance(n, AccChain): total += O_SCALAR + O_TERM * (_nterms(n.first) + sum(_nterms(e) for e in n.rest))
            else:
                k_ = 3 if n.builtin == "fmins" else 1                  # min = neg, max, neg
                if measured and not n.v2: total += k_ * (O_DSD_1D + max(0.0, n.length.subst(env)) / RATE_1D)
                elif measured and FLAT_2D and _flat_len(K, n, env) is not None: total += k_ * (O_DSD_FLAT + _flat_len(K, n, env) / RATE_FLAT)
                elif measured: total += k_ * (O_DSD_2D + max(0.0, n.length.subst(env)) * max(0.0, n.length2.subst(env)) / RATE_2D)
                else: total += k_ * (O_DSD + max(0.0, n.length.subst(env)) * (max(0.0, n.length2.subst(env)) if n.v2 else 1.0) / RATE)
    measured = TILE_COST == "measured"
    run(body, env0)
    if measured: total += O_CALL
    return {"cycles": total, **report}


# a flat sweep over a halo frame is a 1-D vector: it takes the jointly fitted 1-D constants (fit_unified.json), so the
# applications are priced by the same constant set as every kernel.  (The batch18 compute shares alone suggest 47 +
# len / 1.22; experiments/fit_unified_40pt.json refits these two names together with all other constants.)
O_DSD_FLAT, RATE_FLAT = O_DSD_1D, RATE_1D


def _flat_len(K: Kernel, n: "VecStmt", env) -> Optional[float]:
    """FLAT_2D (2026-12-05): a 2-D statement the emitter writes as one mem1d vector over the rectangle is priced as that
    1-D vector, length (rows - 1) * row stride + cols (it was priced with the mem4d rate, ~4x too fast for a halo frame)"""
    st = int(sum(i.coeff(n.v) * s_ for i, s_ in zip(n.dst.idx, _STRIDES.get(n.dst.arr, (1, 1)))))
    st2 = int(sum(i.coeff(n.v2) * s_ for i, s_ in zip(n.dst.idx, _STRIDES.get(n.dst.arr, (1, 1)))))
    cols, rows = max(0.0, n.length.subst(env)), max(0.0, n.length2.subst(env))
    if not getattr(K, "flat_halo", False): return None    # stencil frames only: the dense tiles keep the fitted 2-D constants (fit_unified)
    if st != 1 or st2 < cols: return None
    return (rows - 1) * st2 + cols


def _nsqrt(e) -> int:
    if isinstance(e, Call): return (1 if "sqrt" in e.fn else 0) + _nsqrt(e.a)
    if isinstance(e, Bin): return _nsqrt(e.a) + _nsqrt(e.b)
    return 0


# ------------------------------------------------------------------------------------------ kernel library in the IR
def _nm(base, dims): return base + "_" + "x".join(str(dims[k]) for k in sorted(dims))


def k_lu(shapes) -> Kernel:
    """in-place LU without pivoting on a b x b tile: A <- packed unit-lower L and upper U.  shapes: [(b, b)]"""
    b = shapes[0][0]; K = Kernel(_nm("lu", {"b": b}), {"A": 2}, {"b": b}); A = K.A("A")
    with K.loop("k", 0, "b"):
        with K.loop("i", "k+1", "b"):
            K.assign(A("i", "k"), A("i", "k") / A("k", "k"))
        with K.loop("i", "k+1", "b"):
            with K.loop("j", "k+1", "b"):
                K.assign(A("i", "j"), A("i", "j") - A("i", "k") * A("k", "j"))
    return K


def k_trsm_lu(shapes) -> Kernel:
    """U = L^{-1} B with L unit-lower packed in LU (b x b); X, B are b x n.  shapes: [X (b,n), LU (b,b), B (b,n)]"""
    b, n = shapes[0]; K = Kernel(_nm("trsm_lu", {"b": b, "n": n}), {"X": 2, "LU": 2, "B": 2}, {"b": b, "n": n}); X, LU, B = K.A("X"), K.A("LU"), K.A("B")
    with K.loop("i", 0, "b"):
        with K.loop("j", 0, "n"):
            K.assign(X("i", "j"), B("i", "j"))
    with K.loop("i", 0, "b"):
        with K.loop("k", 0, "i"):
            with K.loop("j", 0, "n"):
                K.assign(X("i", "j"), X("i", "j") - LU("i", "k") * X("k", "j"))
    return K


def k_trsm_ru(shapes) -> Kernel:
    """L = B U^{-1} with U upper packed in LU (b x b); X, B are m x b.  shapes: [X (m,b), LU (b,b), B (m,b)]"""
    m, b = shapes[0]; K = Kernel(_nm("trsm_ru", {"b": b, "m": m}), {"X": 2, "LU": 2, "B": 2}, {"b": b, "m": m}); X, LU, B = K.A("X"), K.A("LU"), K.A("B")
    with K.loop("i", 0, "m"):
        with K.loop("j", 0, "b"):
            K.assign(X("i", "j"), B("i", "j"))
    with K.loop("j", 0, "b"):
        with K.loop("k", 0, "j"):
            with K.loop("i", 0, "m"):
                K.assign(X("i", "j"), X("i", "j") - X("i", "k") * LU("k", "j"))
        with K.loop("i", 0, "m"):
            K.assign(X("i", "j"), X("i", "j") / LU("j", "j"))
    return K


def k_chol(shapes) -> Kernel:
    """right-looking Cholesky of a b x b tile.  shapes: [L (b,b), A (b,b)]"""
    b = shapes[0][0]; K = Kernel(_nm("chol", {"b": b}), {"L": 2, "A": 2}, {"b": b}); L, A = K.A("L"), K.A("A")
    with K.loop("i", 0, "b"):
        with K.loop("j", 0, "b"):
            K.assign(L("i", "j"), A("i", "j"))
    with K.loop("k", 0, "b"):
        K.assign(L("k", "k"), sqrt(L("k", "k")))
        with K.loop("i", "k+1", "b"):
            K.assign(L("i", "k"), L("i", "k") / L("k", "k"))
        with K.loop("j", "k+1", "b"):
            with K.loop("i", "j", "b"):
                K.assign(L("i", "j"), L("i", "j") - L("i", "k") * L("j", "k"))
    with K.loop("i", 0, "b"):
        with K.loop("j", "i+1", "b"):
            K.assign(L("i", "j"), 0.0)
    return K


def k_gemm(shapes, sign: int = 1) -> Kernel:
    """C (+|-)= A B.  shapes: [C (m,n), A (m,k), B (k,n)] -- any rectangle"""
    (m, n), (_, k), _ = shapes; base = "gemm_add" if sign > 0 else "gemm_sub"
    K = Kernel(_nm(base, {"m": m, "k": k, "n": n}), {"C": 2, "A": 2, "B": 2}, {"m": m, "k": k, "n": n}); C, A, B = K.A("C"), K.A("A"), K.A("B")
    if GEMM_FORM == "outer":
        _outer_update(K, C, lambda: A("i", "kk"), lambda: B("kk", "j"), sign, m, n)
        return K
    with K.loop("i", 0, "m"):
        with K.loop("kk", 0, "k"):
            with K.loop("j", 0, "n"):
                K.assign(C("i", "j"), C("i", "j") + A("i", "kk") * B("kk", "j") if sign > 0 else C("i", "j") - A("i", "kk") * B("kk", "j"))
    return K


def _outer_update(K: "Kernel", C, a_col, b_row, sign: int, m, n):
    """C (+|-)= sum_kk a_col(i, kk) b_row(kk, j) as k rank-1 updates through the scratch T (GEMM_FORM "outer")"""
    T = K.scratch("T", (m, n))
    with K.loop("kk", 0, "k"):
        with K.loop("i", 0, "m"):
            with K.loop("j", 0, "n"):
                K.assign(T("i", "j"), a_col() * b_row())
        with K.loop("i", 0, "m"):
            with K.loop("j", 0, "n"):
                K.assign(C("i", "j"), C("i", "j") + T("i", "j") if sign > 0 else C("i", "j") - T("i", "j"))


def k_trsm(shapes) -> Kernel:
    """X = L^{-1} B, L lower non-unit (b x b); X, B b x n.  shapes: [X (b,n), L (b,b), B (b,n)]"""
    b, n = shapes[0]; K = Kernel(_nm("trsm", {"b": b, "n": n}), {"X": 2, "L": 2, "B": 2}, {"b": b, "n": n}); X, L, B = K.A("X"), K.A("L"), K.A("B")
    with K.loop("i", 0, "b"):
        with K.loop("j", 0, "n"):
            K.assign(X("i", "j"), B("i", "j"))
    with K.loop("i", 0, "b"):
        with K.loop("k", 0, "i"):
            with K.loop("j", 0, "n"):
                K.assign(X("i", "j"), X("i", "j") - L("i", "k") * X("k", "j"))
        with K.loop("j", 0, "n"):
            K.assign(X("i", "j"), X("i", "j") / L("i", "i"))
    return K


def k_trsm_rt(shapes) -> Kernel:
    """X = B L^{-T}, L lower non-unit (b x b); X, B m x b.  shapes: [X (m,b), L (b,b), B (m,b)]"""
    m, b = shapes[0]; K = Kernel(_nm("trsmrt", {"b": b, "m": m}), {"X": 2, "L": 2, "B": 2}, {"b": b, "m": m}); X, L, B = K.A("X"), K.A("L"), K.A("B")
    with K.loop("i", 0, "m"):
        with K.loop("j", 0, "b"):
            K.assign(X("i", "j"), B("i", "j"))
    with K.loop("j", 0, "b"):
        with K.loop("k", 0, "j"):
            with K.loop("i", 0, "m"):
                K.assign(X("i", "j"), X("i", "j") - X("i", "k") * L("j", "k"))
        with K.loop("i", 0, "m"):
            K.assign(X("i", "j"), X("i", "j") / L("j", "j"))
    return K


def k_gemm_nt(shapes, base: str = "gemm_nt") -> Kernel:
    """C -= A B^T.  shapes: [C (m,n), A (m,k), B (n,k)]"""
    (m, n), (_, k), _ = shapes
    K = Kernel(_nm(base, {"m": m, "k": k, "n": n}), {"C": 2, "A": 2, "B": 2}, {"m": m, "k": k, "n": n}); C, A, B = K.A("C"), K.A("A"), K.A("B")
    if GEMM_FORM == "outer":
        _outer_update(K, C, lambda: A("i", "kk"), lambda: B("j", "kk"), -1, m, n)
        return K
    with K.loop("i", 0, "m"):
        with K.loop("kk", 0, "k"):
            with K.loop("j", 0, "n"):
                K.assign(C("i", "j"), C("i", "j") - A("i", "kk") * B("j", "kk"))
    return K


def k_stencil5(shapes, streams=None) -> Kernel:
    """Jacobi 5-point on a bx x by tile with the four halo strips as fabric STREAMS:
         u <- 1/4 (up + down + left + right), halos n[by], s[by] (rows) and w[bx], e[bx] (columns)
       arrays in schedule order: u (out, in place), tmp, n, s, w, e.   Each strip is consumed by exactly one vector
       statement, in order, so it never lands in memory.
       streams: which of n, s, w, e actually arrive from the fabric for this instance (an edge tile's missing
       neighbour is a zero strip in memory); default all four."""
    bx, by = shapes[0]
    strm = set(("n", "s", "w", "e") if streams is None else streams) & {"n", "s", "w", "e"}
    K = Kernel(_nm("stencil5", {"bx": bx, "by": by}) + "_s" + "".join(sorted(strm)), {"u": 2, "tmp": 2, "n": 1, "s": 1, "w": 1, "e": 1}, {"bx": bx, "by": by},
               streams={a: "in" for a in sorted(strm)})
    u, tmp, n, s_, w, e = (K.A(x) for x in ("u", "tmp", "n", "s", "w", "e"))
    with K.loop("j", 0, "by"): K.assign(tmp(0, "j"), n("j") + u(1, "j"))                       # top row: halo above
    with K.loop("i", 1, "bx-1"):
        with K.loop("j", 0, "by"): K.assign(tmp("i", "j"), u("i-1", "j") + u("i+1", "j"))
    with K.loop("j", 0, "by"): K.assign(tmp("bx-1", "j"), u("bx-2", "j") + s_("j"))             # bottom row: halo below
    with K.loop("i", 0, "bx"):
        with K.loop("j", 1, "by"): K.assign(tmp("i", "j"), tmp("i", "j") + u("i", "j-1"))
    with K.loop("i", 0, "bx"):
        with K.loop("j", 0, "by-1"): K.assign(tmp("i", "j"), tmp("i", "j") + u("i", "j+1"))
    with K.loop("i", 0, "bx"): K.assign(tmp("i", 0), tmp("i", 0) + w("i"))                     # left column: halo left
    with K.loop("i", 0, "bx"): K.assign(tmp("i", "by-1"), tmp("i", "by-1") + e("i"))           # right column: halo right
    with K.loop("i", 0, "bx"):
        with K.loop("j", 0, "by"): K.assign(u("i", "j"), tmp("i", "j") * 0.25)
    return K


def k_stencil_col(shapes, streams=None) -> Kernel:
    """column-per-PE 3D 6-neighbour Jacobi (dataflow.stencil_col; the mapping of csl-examples 25-pt-stencil and
    EPCC wse-stencil loop-kernel):  out[z] = 1/6 (n[z] + s[z] + w[z] + e[z] + u[z-1] + u[z+1]), zero beyond the
    column ends.  arrays in schedule order: out (Z), u (Z), n, s, w, e (the four neighbour columns, each consumed
    by exactly one vector statement so they can arrive as fabric streams; an edge PE's missing neighbour is a zero
    column in memory)."""
    (Z,) = shapes[0][:1]
    strm = set(("n", "s", "w", "e") if streams is None else streams) & {"n", "s", "w", "e"}
    K = Kernel(_nm("stencil_col", {"Z": Z}) + "_s" + "".join(sorted(strm)), {"out": 1, "u": 1, "n": 1, "s": 1, "w": 1, "e": 1}, {"Z": Z},
               streams={a: "in" for a in sorted(strm)})
    out, u, n, s_, w, e = (K.A(x) for x in ("out", "u", "n", "s", "w", "e"))
    with K.loop("z", 0, "Z"): K.assign(out("z"), n("z") * 1.0)
    with K.loop("z", 0, "Z"): K.assign(out("z"), out("z") + s_("z"))
    with K.loop("z", 0, "Z"): K.assign(out("z"), out("z") + w("z"))
    with K.loop("z", 0, "Z"): K.assign(out("z"), out("z") + e("z"))
    with K.loop("z", 1, "Z"): K.assign(out("z"), out("z") + u("z-1"))
    with K.loop("z", 0, "Z-1"): K.assign(out("z"), out("z") + u("z+1"))
    with K.loop("z", 0, "Z"): K.assign(out("z"), out("z") * (1.0 / 6.0))
    return K


# name -> constructor(shapes); shapes = [(rows, cols)] per array in the kernel's argument order (outputs first)
def k_add(shapes) -> Kernel:
    """X += Y (the fold of a 2.5D partial / a reduction-tree node), one fadds per row"""
    (m, n), _ = shapes[:2]
    K = Kernel(_nm("add", {"m": m, "n": n}), {"X": 2, "Y": 2}, {"m": m, "n": n}); X, Y = K.A("X"), K.A("Y")
    with K.loop("i", 0, "m"):
        with K.loop("j", 0, "n"):
            K.assign(X("i", "j"), X("i", "j") + Y("i", "j"))
    return K


def k_copy(shapes) -> Kernel:
    """X = Y (the landing of a broadcast result into the receiver's own block; allreduce, 2026-12-01)"""
    (m, n), _ = shapes[:2]
    K = Kernel(_nm("copy", {"m": m, "n": n}), {"X": 2, "Y": 2}, {"m": m, "n": n}); X, Y = K.A("X"), K.A("Y")
    with K.loop("i", 0, "m"):
        with K.loop("j", 0, "n"):
            K.assign(X("i", "j"), Y("i", "j") * 1.0)
    return K


LIBRARY = {"stencil": k_stencil5, "stencil_col": k_stencil_col, "add": k_add, "copy": k_copy, "lu": k_lu, "trsm_lu": k_trsm_lu, "trsm_ru": k_trsm_ru, "chol": k_chol, "trsm": k_trsm, "trsmrt": k_trsm_rt,
           "gemm_add": lambda sh: k_gemm(sh, 1), "gemm_sub": lambda sh: k_gemm(sh, -1),
           "gemm_nt": k_gemm_nt, "gemm": lambda sh: k_gemm_nt(sh, "gemm"), "syrk": lambda sh: k_gemm_nt(sh, "syrk")}


def instance(name: str, shapes, streams=None) -> Kernel:
    """a kernel of the library (or a user-registered one) instantiated for concrete array shapes.
    streams: argument names that arrive as fabric streams for this instance (only kernels whose constructor takes
    `streams` can use them; the others get a plain-memory instance)."""
    ctor = LIBRARY[name]
    try: K = ctor(list(shapes), streams=streams) if streams is not None else ctor(list(shapes))
    except TypeError: K = ctor(list(shapes))
    K.base = name; K.shapes = [tuple(x) for x in shapes]
    return K


def streamable(name: str, shapes) -> set:
    """the argument names a kernel CAN take as fabric streams (its default instance's declaration)"""
    try: return set(LIBRARY[name](list(shapes)).streams)
    except Exception: return set()


def strides_of(K: Kernel) -> Dict[str, Tuple[int, int]]:
    """row-major element strides of every array of an instantiated kernel"""
    out = {a: ((sh[1], 1) if len(sh) == 2 else (1,)) for a, sh in zip(K.arrays, K.shapes)}
    out.update({t: ((sh[1], 1) if len(sh) == 2 else (1,)) for t, sh in getattr(K, "tmp", {}).items()})
    return out


if __name__ == "__main__":
    import numpy as np, sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler")); import localgen
    rng = np.random.default_rng(0)
    def chk(name, shapes, mats, err_fn):
        K = instance(name, shapes); d = localgen.Decls("var")
        text, rep = emit(K, strides_of(K), d); c = cost(K)
        interpret(K, mats); err = err_fn(mats)
        print(f"{K.name:22s} vector {c['vector']} interchanged {c['interchanged']} scalar {c['scalar']}  model {c['cycles']:7.0f}  IR-vs-numpy {err:.1e}")
    b, m, n, k = 8, 4, 12, 8
    A = rng.standard_normal((b, b)).astype(np.float32) + b * np.eye(b, dtype=np.float32)
    M = A.copy(); chk("lu", [(b, b)], {"A": M}, lambda mm: np.abs((np.tril(mm["A"], -1) + np.eye(b)) @ np.triu(mm["A"]) - A).max())
    S_ = A @ A.T; chk("chol", [(b, b), (b, b)], {"L": np.zeros((b, b), np.float32), "A": S_.copy()}, lambda mm: np.abs(mm["L"] - np.linalg.cholesky(S_)).max())
    Bm = rng.standard_normal((b, n)).astype(np.float32)
    chk("trsm_lu", [(b, n), (b, b), (b, n)], {"X": np.zeros((b, n), np.float32), "LU": A, "B": Bm}, lambda mm: np.abs((np.tril(A, -1) + np.eye(b)) @ mm["X"] - Bm).max())
    chk("trsm", [(b, n), (b, b), (b, n)], {"X": np.zeros((b, n), np.float32), "L": A, "B": Bm}, lambda mm: np.abs(np.tril(A) @ mm["X"] - Bm).max())
    Bm2 = rng.standard_normal((m, b)).astype(np.float32)
    chk("trsm_ru", [(m, b), (b, b), (m, b)], {"X": np.zeros((m, b), np.float32), "LU": A, "B": Bm2}, lambda mm: np.abs(mm["X"] @ np.triu(A) - Bm2).max())
    chk("trsmrt", [(m, b), (b, b), (m, b)], {"X": np.zeros((m, b), np.float32), "L": A, "B": Bm2}, lambda mm: np.abs(mm["X"] @ np.tril(A).T - Bm2).max())
    C = rng.standard_normal((m, n)).astype(np.float32); Am = rng.standard_normal((m, k)).astype(np.float32); Bk = rng.standard_normal((k, n)).astype(np.float32); C0 = C.copy()
    chk("gemm_add", [(m, n), (m, k), (k, n)], {"C": C, "A": Am, "B": Bk}, lambda mm: np.abs(mm["C"] - (C0 + Am @ Bk)).max())
    C = C0.copy(); Bn = rng.standard_normal((n, k)).astype(np.float32)
    chk("gemm_nt", [(m, n), (m, k), (n, k)], {"C": C, "A": Am, "B": Bn}, lambda mm: np.abs(mm["C"] - (C0 - Am @ Bn.T)).max())
    print("\n--- generated CSL for gemm_add 4x8x12 ---"); K = instance("gemm_add", [(m, n), (m, k), (k, n)]); print(emit(K, strides_of(K), localgen.Decls("var"))[0])
