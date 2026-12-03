"""
IR 1: block-operation DAG (algorithm layer, hardware-independent).

Borrowed from:
  * SLATE / PLASMA  -- the tile-operation vocabulary (TRSM, GEMM, INV, AXPY-like adds)
  * egg / egglog    -- hash-consed DAG: identical sub-terms are ONE node (sharing)
  * Legion / Halide -- this IR says WHAT is computed; nothing here says WHERE or WHEN

Two levels inside the same class:
  * block level : structural nodes allowed (LBLOCK, BLOCK, VSTACK) and ops on them
                  (this is exactly what the e-graph produces)
  * tile level  : every TRSM / INV / GEMM / ADD acts on single tiles; `lower()` turns
                  block level into tile level by applying the block rules deterministically
"""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# Node / DAG
# ----------------------------------------------------------------------------
TILE_OPS = {"TRSM", "INV", "GEMM", "ADD", "SUB", "NEG"}
STRUCT_OPS = {"VSTACK", "LBLOCK", "BLOCK"}


@dataclass(frozen=True)
class Node:
    id: int
    op: str                      # LEAF | TRSM | INV | GEMM | ADD | SUB | NEG | VSTACK | LBLOCK | BLOCK
    inputs: Tuple[int, ...]
    shape: Tuple[int, int]       # rows, cols (in scalar units)
    name: Optional[str] = None   # leaf name
    coord: Optional[Tuple[int, int]] = None   # block-row / block-col of a leaf tile, if known


class DAG:
    """Hash-consed DAG. `make` returns an existing node for an identical (op, inputs)."""

    def __init__(self):
        self.nodes: List[Node] = []
        self._memo: Dict[tuple, int] = {}
        self.root: Optional[int] = None

    # -- construction ---------------------------------------------------------
    def leaf(self, name: str, shape: Tuple[int, int], coord=None) -> int:
        key = ("LEAF", name)
        if key in self._memo:
            return self._memo[key]
        n = Node(len(self.nodes), "LEAF", (), shape, name, coord)
        self.nodes.append(n)
        self._memo[key] = n.id
        return n.id

    def make(self, op: str, *inputs: int) -> int:
        key = (op, tuple(inputs))
        if key in self._memo:
            return self._memo[key]
        shape = self._infer_shape(op, inputs)
        n = Node(len(self.nodes), op, tuple(inputs), shape)
        self.nodes.append(n)
        self._memo[key] = n.id
        return n.id

    def _infer_shape(self, op, inputs):
        s = [self.nodes[i].shape for i in inputs]
        if op == "TRSM":
            assert s[0][0] == s[0][1] == s[1][0], f"TRSM shape mismatch {s}"
            return s[1]
        if op == "INV":
            assert s[0][0] == s[0][1]
            return s[0]
        if op == "GEMM":
            assert s[0][1] == s[1][0], f"GEMM shape mismatch {s}"
            return (s[0][0], s[1][1])
        if op in ("ADD", "SUB"):
            assert s[0] == s[1], f"{op} shape mismatch {s}"
            return s[0]
        if op == "NEG":
            return s[0]
        if op == "VSTACK":
            assert s[0][1] == s[1][1]
            return (s[0][0] + s[1][0], s[0][1])
        if op == "LBLOCK":        # [[a 0];[c d]]
            a, c, d = s
            assert a[0] == a[1] and d[0] == d[1] and c == (d[0], a[1])
            return (a[0] + d[0], a[1] + d[1])
        if op == "BLOCK":         # [[a b];[c d]]
            a, b, c, d = s
            assert a[0] == b[0] and c[0] == d[0] and a[1] == c[1] and b[1] == d[1]
            return (a[0] + c[0], a[1] + b[1])
        raise ValueError(op)

    # -- queries ---------------------------------------------------------------
    def topo(self, root: Optional[int] = None) -> List[int]:
        root = self.root if root is None else root
        seen, order = set(), []

        def visit(i):
            if i in seen:
                return
            seen.add(i)
            for j in self.nodes[i].inputs:
                visit(j)
            order.append(i)
        visit(root)
        return order

    def is_tile_level(self) -> bool:
        for i in self.topo():
            n = self.nodes[i]
            if n.op in TILE_OPS and any(self.nodes[j].op in STRUCT_OPS for j in n.inputs):
                return False
        return True

    def flops(self, i: int) -> float:
        n = self.nodes[i]
        s = [self.nodes[j].shape for j in n.inputs]
        if n.op == "TRSM":
            return s[0][0] ** 2 * s[1][1]
        if n.op == "INV":
            return s[0][0] ** 3 / 3
        if n.op == "GEMM":
            return 2 * s[0][0] * s[0][1] * s[1][1]
        if n.op in ("ADD", "SUB", "NEG"):
            return s[0][0] * s[0][1]
        return 0.0

    def metrics(self) -> dict:
        order = self.topo()
        total = sum(self.flops(i) for i in order)
        # critical path weighted by flops (pure-compute critical path)
        cp = {}
        for i in order:
            n = self.nodes[i]
            cp[i] = self.flops(i) + max((cp[j] for j in n.inputs), default=0.0)
        counts = {}
        for i in order:
            counts[self.nodes[i].op] = counts.get(self.nodes[i].op, 0) + 1
        return {"nodes": len(order), "flops": total,
                "critical_path_flops": cp[self.root], "by_op": counts}

    # -- numeric evaluation ----------------------------------------------------
    def evaluate(self, leaves: Dict[str, np.ndarray]) -> np.ndarray:
        val = {}
        for i in self.topo():
            n = self.nodes[i]
            a = [val[j] for j in n.inputs]
            if n.op == "LEAF":
                val[i] = np.asarray(leaves[n.name], dtype=float)
            elif n.op == "TRSM":
                val[i] = np.linalg.solve(a[0], a[1])
            elif n.op == "INV":
                val[i] = np.linalg.inv(a[0])
            elif n.op == "GEMM":
                val[i] = a[0] @ a[1]
            elif n.op == "ADD":
                val[i] = a[0] + a[1]
            elif n.op == "SUB":
                val[i] = a[0] - a[1]
            elif n.op == "NEG":
                val[i] = -a[0]
            elif n.op == "VSTACK":
                val[i] = np.vstack(a)
            elif n.op == "LBLOCK":
                A, C, D = a
                val[i] = np.block([[A, np.zeros((A.shape[0], D.shape[1]))], [C, D]])
            elif n.op == "BLOCK":
                A, B, C, D = a
                val[i] = np.block([[A, B], [C, D]])
            else:
                raise ValueError(n.op)
        return val[self.root]

    def pretty(self, i: Optional[int] = None, depth=0) -> str:
        i = self.root if i is None else i
        n = self.nodes[i]
        if n.op == "LEAF":
            return n.name
        return f"{n.op}({', '.join(self.pretty(j) for j in n.inputs)})"


# ----------------------------------------------------------------------------
# Export: egglog term (its Python repr) -> block-level DAG
# ----------------------------------------------------------------------------
def from_egglog_expr(expr, leaf_shapes: Dict[str, Tuple[int, int]],
                     leaf_coords: Optional[Dict[str, Tuple[int, int]]] = None) -> DAG:
    """Parse the repr egglog prints (valid Python: Mat("L11"), solve(a,b), a*b, ...,
    with optional `_Mat_k = ...` let-bindings on leading lines)."""
    text = str(expr)
    dag = DAG()
    coords = leaf_coords or {}

    class Ref:  # wraps a node id so Python operators build the DAG
        def __init__(self, i): self.i = i
        def __mul__(self, o): return Ref(dag.make("GEMM", self.i, o.i))
        def __add__(self, o): return Ref(dag.make("ADD", self.i, o.i))
        def __sub__(self, o): return Ref(dag.make("SUB", self.i, o.i))

    env = {
        "Mat": lambda name: Ref(dag.leaf(name, leaf_shapes[name], coords.get(name))),
        "solve": lambda l, b: Ref(dag.make("TRSM", l.i, b.i)),
        "inv": lambda l: Ref(dag.make("INV", l.i)),
        "neg": lambda a: Ref(dag.make("NEG", a.i)),
        "vblock": lambda t, b: Ref(dag.make("VSTACK", t.i, b.i)),
        "lblock": lambda a, c, d: Ref(dag.make("LBLOCK", a.i, c.i, d.i)),
        "block": lambda a, b, c, d: Ref(dag.make("BLOCK", a.i, b.i, c.i, d.i)),
    }
    # turn "x = expr" lines into assignments and the last expression into __result__
    stmts = []
    body = text.strip()
    # split on top-level newlines that start a new statement (no leading space)
    chunks, buf = [], []
    for l in body.splitlines():
        if buf and not l.startswith((" ", "\t", ")", "]", ",")) and l.strip():
            chunks.append("\n".join(buf)); buf = []
        buf.append(l)
    if buf:
        chunks.append("\n".join(buf))
    for c in chunks[:-1]:
        stmts.append(c)
    stmts.append("__result__ = " + chunks[-1])
    code = "\n".join(stmts)
    local = {}
    exec(compile(ast.parse(code), "<egglog>", "exec"), env, local)
    dag.root = local["__result__"].i
    return dag


# ----------------------------------------------------------------------------
# Lowering: block level -> tile level (deterministic application of the block rules)
# ----------------------------------------------------------------------------
def lower(src: DAG) -> DAG:
    """Rewrite every TRSM/INV/GEMM/ADD/SUB/NEG whose operand is a structural node, using
    R1 (block substitution), R3 (block inverse), R4 (block x vstack), element-wise add.
    The choices the e-graph made (where it put INV vs TRSM) are preserved; only the
    *unexpanded* remainders get the default expansion."""
    dst = DAG()
    memo: Dict[int, int] = {}

    def struct(i):   # structural decomposition of a dst node, or None
        n = dst.nodes[i]
        return n if n.op in STRUCT_OPS else None

    def conv(i: int) -> int:
        if i in memo:
            return memo[i]
        n = src.nodes[i]
        ins = [conv(j) for j in n.inputs]
        r = build(n.op, ins, n)
        memo[i] = r
        return r

    def quad(sn):
        """(a, b, c, d) view of a 2x2 structural node; None marks a zero block."""
        if sn.op == "LBLOCK":
            a, c, d = sn.inputs
            return (a, None, c, d)
        if sn.op == "BLOCK":
            return tuple(sn.inputs)
        raise ValueError(f"quad of {sn.op}")

    def mkquad(q):
        a, b, c, d = q
        assert a is not None and d is not None
        if b is None and c is None:
            raise ValueError("block-diagonal result not representable")  # not produced by our rules
        if b is None:
            return dst.make("LBLOCK", a, c, d)
        if c is None:
            raise ValueError("upper-triangular result not representable")
        return dst.make("BLOCK", a, b, c, d)

    def bmul(x, y):
        return None if x is None or y is None else build("GEMM", [x, y])

    def bsum(x, y):
        if x is None:
            return y
        if y is None:
            return x
        return build("ADD", [x, y])

    def bsub(x, y):
        if y is None:
            return x
        if x is None:
            return build("NEG", [y])
        return build("SUB", [x, y])

    def build(op, ins, n=None) -> int:
        if op == "LEAF":
            return dst.leaf(n.name, n.shape, n.coord)
        if op in STRUCT_OPS:
            return dst.make(op, *ins)
        if op == "TRSM":
            L, B = ins
            sL, sB = struct(L), struct(B)
            if sL is None and sB is None:
                return dst.make("TRSM", L, B)
            if sL is not None and sL.op == "LBLOCK":
                l11, l21, l22 = sL.inputs
                if sB is not None and sB.op == "VSTACK":
                    b1, b2 = sB.inputs
                    x1 = build("TRSM", [l11, b1])
                    t = build("GEMM", [l21, x1])
                    r = build("SUB", [b2, t])
                    x2 = build("TRSM", [l22, r])
                    return dst.make("VSTACK", x1, x2)
                if sB is not None:          # matrix right-hand side: column by column
                    b11, b12, b21, b22 = quad(sB)
                    def col(bt, bb):
                        x1 = None if bt is None else build("TRSM", [l11, bt])
                        r = bsub(bb, bmul(l21, x1))
                        x2 = None if r is None else build("TRSM", [l22, r])
                        return x1, x2
                    x11, x21 = col(b11, b21)
                    x12, x22 = col(b12, b22)
                    return mkquad((x11, x12, x21, x22))
                raise ValueError("TRSM of block L with tile B: shape mismatch")
            raise ValueError(f"cannot lower TRSM with operands {sL and sL.op}, {sB and sB.op}")
        if op == "INV":
            (L,) = ins
            sL = struct(L)
            if sL is None:
                return dst.make("INV", L)
            if sL.op == "LBLOCK":
                l11, l21, l22 = sL.inputs
                i11 = build("INV", [l11]); i22 = build("INV", [l22])
                t = build("GEMM", [l21, i11])
                t = build("GEMM", [i22, t])
                c = build("NEG", [t])
                return dst.make("LBLOCK", i11, c, i22)
            raise ValueError("INV of full block matrix not supported")
        if op == "GEMM":
            A, B = ins
            sA, sB = struct(A), struct(B)
            if sA is None and sB is None:
                return dst.make("GEMM", A, B)
            if sA is not None and sB is not None:
                qa = quad(sA)
                if sB.op == "VSTACK":
                    x, y = sB.inputs
                    top = bsum(bmul(qa[0], x), bmul(qa[1], y))
                    bot = bsum(bmul(qa[2], x), bmul(qa[3], y))
                    return dst.make("VSTACK", top, bot)
                qb = quad(sB)
                # 2x2 block product, None = zero block
                r = (bsum(bmul(qa[0], qb[0]), bmul(qa[1], qb[2])),
                     bsum(bmul(qa[0], qb[1]), bmul(qa[1], qb[3])),
                     bsum(bmul(qa[2], qb[0]), bmul(qa[3], qb[2])),
                     bsum(bmul(qa[2], qb[1]), bmul(qa[3], qb[3])))
                return mkquad(r)
            if sA is not None and sA.op == "VSTACK" and sB is None:
                x, y = sA.inputs
                return dst.make("VSTACK", build("GEMM", [x, B]), build("GEMM", [y, B]))
            raise ValueError(f"cannot lower GEMM with operands {sA and sA.op}, {sB and sB.op}")
        if op in ("ADD", "SUB"):
            A, B = ins
            sA, sB = struct(A), struct(B)
            if sA is None and sB is None:
                return dst.make(op, A, B)
            if sA is not None and sB is not None:
                if sA.op == sB.op == "VSTACK":
                    return dst.make("VSTACK", build(op, [sA.inputs[0], sB.inputs[0]]),
                                    build(op, [sA.inputs[1], sB.inputs[1]]))
                qa, qb = quad(sA), quad(sB)
                f = bsum if op == "ADD" else bsub
                return mkquad(tuple(f(x, y) for x, y in zip(qa, qb)))
            raise ValueError(f"cannot lower {op} with operands {sA and sA.op}, {sB and sB.op}")
        if op == "NEG":
            (A,) = ins
            sA = struct(A)
            if sA is None:
                return dst.make("NEG", A)
            if sA.op == "VSTACK":
                return dst.make("VSTACK", build("NEG", [sA.inputs[0]]), build("NEG", [sA.inputs[1]]))
            if sA.op == "LBLOCK":
                a, c, d = sA.inputs
                return dst.make("LBLOCK", build("NEG", [a]), build("NEG", [c]), build("NEG", [d]))
            if sA.op == "BLOCK":
                return dst.make("BLOCK", *[build("NEG", [x]) for x in sA.inputs])
            raise ValueError("NEG of unknown structure")
        raise ValueError(op)

    dst.root = conv(src.root)
    assert dst.is_tile_level()
    return dst
