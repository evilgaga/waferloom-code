"""
IR2 v0.2: a tile op runs on a GROUP of PEs (a rectangle), not on one PE.

Three layers (see the plan doc):
  algorithm layer  : block-level DAG from the e-graph (dag.py, unchanged)
  group mapping    : block -> PE rectangle; this file
  in-group kernel  : parameterized cost formulas cost(op, block dims, group shape),
                     never expanded into DAG nodes

Borrowed: Timeloop mapspace (spatial split factors = group shape), AutoSA (space-time
cost of a loop nest on a PE rectangle), HPF/ScaLAPACK (alignment + redistribution cost),
SUMMA / collectives_2d (in-fabric row/col broadcast), WSE facts: 24 routable colors,
48 KB per PE, static routes, boundary-parallel transfer between adjacent rectangles.

All formulas are v0.2 placeholders with the RIGHT PARAMETRIC SHAPE; constants are to
be calibrated against WSE measurements in week 11-12.
"""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from dag import DAG, Node, TILE_OPS


@dataclass(frozen=True)
class Group:
    r0: int
    c0: int
    h: int
    w: int

    @property
    def size(self): return self.h * self.w
    @property
    def shape(self): return (self.h, self.w)
    def rows(self): return range(self.r0, self.r0 + self.h)
    def cols(self): return range(self.c0, self.c0 + self.w)


@dataclass
class Mesh:
    P: int
    Q: int
    alpha: float = 1.0        # per-hop latency (cycles)
    beta: float = 1.0         # cycles per word per link (1 word/cycle/link)
    gamma: float = 1.0        # cycles per flop per PE
    colors: int = 24          # routable colors
    mem_words: int = 12000    # usable fp32 words per PE (48 KB, no buffers reserved yet)

    def hops(self, a: Group, b: Group) -> int:
        """Manhattan gap between two rectangles (0 if they touch)."""
        dr = max(0, max(a.r0, b.r0) - min(a.r0 + a.h, b.r0 + b.h) + 0)
        dc = max(0, max(a.c0, b.c0) - min(a.c0 + a.w, b.c0 + b.w) + 0)
        return dr + dc


# ----------------------------------------------------------------------------
# In-group kernel cost model  (placeholders with the right parametric shape)
# ----------------------------------------------------------------------------
def kernel_time(op: str, dims: List[Tuple[int, int]], g: Group, m: Mesh) -> float:
    h, w = g.h, g.w
    a, b, c = m.alpha, m.beta, m.gamma
    stages = max(h, w)                    # SUMMA-style panel stages; each costs a bcast latency
    if op == "GEMM":                      # (p x k) @ (k x n), SUMMA on h x w
        (p, k), (_, n) = dims
        if h * w == 1:
            return c * 2 * p * k * n
        return (c * 2 * p * k * n / (h * w)            # local compute, perfectly split
                + b * (p * k / h + k * n / w)           # words each PE receives via row/col bcast
                + a * (h + w) * stages)                 # bcast latency per stage x stages
    if op == "TRSM":                      # lower n x n, rhs n x r; substitution down the rows
        (n, _), (_, r) = dims
        if h * w == 1:
            return c * n * n * r
        local = c * n * n * r / (h * w)
        chain = h * (a * (h + w) + b * (n / h) * (r / w))   # h sequential row-stages
        return local + chain
    if op == "INV":                       # triangular inverse, block-recursive
        (n, _), = dims
        if h * w == 1:
            return c * n ** 3 / 3
        local = c * n ** 3 / (3 * h * w)
        chain = h * (a * (h + w) + b * (n / h) * (n / w))
        return local + chain
    if op in ("ADD", "SUB", "NEG"):
        (p, n) = dims[0]
        return c * p * n / (h * w)
    raise ValueError(op)


def kernel_colors(op: str, g: Group) -> int:
    """distinct routable colors a kernel needs inside its group (static routes)."""
    if g.size == 1:
        return 0
    return {"GEMM": 2, "TRSM": 2, "INV": 2, "ADD": 0, "SUB": 0, "NEG": 0}[op]   # row+col bcast


# ----------------------------------------------------------------------------
# Inter-group transfer: boundary-parallel, plus redistribution if shapes differ
# ----------------------------------------------------------------------------
def transfer_time(words: int, src: Group, dst: Group, m: Mesh) -> Tuple[float, str]:
    if src == dst:
        return 0.0, "local"
    same_rows = (src.r0 == dst.r0 and src.h == dst.h)
    same_cols = (src.c0 == dst.c0 and src.w == dst.w)
    if same_rows:
        lanes, pattern = src.h, "row-shift"
    elif same_cols:
        lanes, pattern = src.w, "col-shift"
    else:
        lanes, pattern = min(src.h, src.w, dst.h, dst.w), "diag"
    t = m.alpha * (m.hops(src, dst) + 1) + m.beta * words / lanes
    if src.shape != dst.shape:            # layout mismatch: redistribute inside dst
        t += m.alpha * (dst.h + dst.w) + m.beta * words / dst.size
        pattern += "+redistribute"
    return t, pattern


@dataclass
class Edge:
    tile: int
    src: Group
    dst: Group
    words: int
    t_send: float
    t_arrive: float
    pattern: str


@dataclass
class MappedDAG2:
    dag: DAG
    mesh: Mesh
    place: Dict[int, Group]
    t_start: Dict[int, float] = field(default_factory=dict)
    t_end: Dict[int, float] = field(default_factory=dict)
    edges: List[Edge] = field(default_factory=list)

    def metrics(self) -> dict:
        order = self.dag.topo()
        ops = [i for i in order if self.dag.nodes[i].op in TILE_OPS]
        makespan = max(self.t_end.values()) if self.t_end else 0.0
        # colors: one per distinct (src,dst) group pair + kernel colors per group (max over ops)
        pairs = {(e.src, e.dst) for e in self.edges}
        kcol: Dict[Group, int] = {}
        for i in ops:
            g = self.place[i]
            kcol[g] = max(kcol.get(g, 0), kernel_colors(self.dag.nodes[i].op, g))
        colors = len(pairs) + (max(kcol.values()) if kcol else 0)
        # memory: words resident per PE (upper bound: every tile a group ever holds)
        words_per_group: Dict[Group, int] = {}
        for i in order:
            n = self.dag.nodes[i]
            if n.op in TILE_OPS or n.op == "LEAF":
                g = self.place[i]
                words_per_group[g] = words_per_group.get(g, 0) + n.shape[0] * n.shape[1]
        for e in self.edges:
            n = self.dag.nodes[e.tile]
            words_per_group[e.dst] = words_per_group.get(e.dst, 0) + n.shape[0] * n.shape[1]
        mem_pe = max(v / g.size for g, v in words_per_group.items())
        busy: Dict[Group, float] = {}
        for i in ops:
            busy[self.place[i]] = busy.get(self.place[i], 0.0) + self.t_end[i] - self.t_start[i]
        pes_used = sum(g.size for g in {self.place[i] for i in ops})
        return {"makespan": makespan, "msgs": len(self.edges),
                "words": sum(e.words for e in self.edges),
                "flops": sum(self.dag.flops(i) for i in ops),
                "colors": colors, "colors_ok": colors <= self.mesh.colors,
                "mem_words_per_pe": mem_pe, "mem_ok": mem_pe <= self.mesh.mem_words,
                "groups": len(busy), "pes_used": pes_used,
                "max_group_busy": max(busy.values()) if busy else 0.0}


# ----------------------------------------------------------------------------
# Group grids: split the mesh into Gr x Gc equal rectangles; block (i,j) -> group
# ----------------------------------------------------------------------------
def group_grid(mesh: Mesh, Gr: int, Gc: int) -> List[List[Group]]:
    assert mesh.P % Gr == 0 and mesh.Q % Gc == 0
    h, w = mesh.P // Gr, mesh.Q // Gc
    return [[Group(r * h, c * w, h, w) for c in range(Gc)] for r in range(Gr)]


def layout_group_cyclic(grid: List[List[Group]]) -> Callable[[Node], Group]:
    Gr, Gc = len(grid), len(grid[0])
    def f(n: Node) -> Group:
        i, j = n.coord
        return grid[i % Gr][j % Gc]
    return f


# ----------------------------------------------------------------------------
# Mapper + ready-time-priority list scheduler (fixes the v0.1 topological-order flaw)
# ----------------------------------------------------------------------------
def map_dag2(dag: DAG, mesh: Mesh, layout: Callable[[Node], Group],
             compute_rule: str = "first-operand") -> MappedDAG2:
    assert dag.is_tile_level()
    order = dag.topo()
    place: Dict[int, Group] = {}
    for i in order:
        n = dag.nodes[i]
        if n.op == "LEAF":
            place[i] = layout(n)
        elif compute_rule == "first-operand":
            place[i] = place[n.inputs[0]]
        elif compute_rule == "largest-operand":
            place[i] = place[max(n.inputs, key=lambda j: dag.nodes[j].shape[0] * dag.nodes[j].shape[1])]
        else:
            raise ValueError(compute_rule)
    md = MappedDAG2(dag, mesh, place)
    # ready-time list scheduling: repeatedly pick the unscheduled op with the smallest
    # data-ready time whose inputs are all scheduled; per-group serial execution.
    t_end = md.t_end
    for i in order:
        if dag.nodes[i].op == "LEAF":
            md.t_start[i] = t_end[i] = 0.0
    pending = [i for i in order if dag.nodes[i].op != "LEAF"]
    gfree: Dict[Group, float] = {}
    edge_cache: Dict[Tuple[int, Group], Edge] = {}

    def ready_time(i):
        n = dag.nodes[i]
        if n.op not in TILE_OPS:
            return max(t_end[j] for j in n.inputs)
        g = place[i]
        r = 0.0
        for j in n.inputs:
            if place[j] == g:
                r = max(r, t_end[j])
            else:
                words = dag.nodes[j].shape[0] * dag.nodes[j].shape[1]
                dt, pat = transfer_time(words, place[j], g, mesh)
                r = max(r, t_end[j] + dt)
        return r

    while pending:
        avail = [i for i in pending if all(j in t_end for j in dag.nodes[i].inputs)]
        i = min(avail, key=lambda k: (ready_time(k), k))
        n = dag.nodes[i]
        if n.op not in TILE_OPS:
            md.t_start[i] = t_end[i] = ready_time(i)
        else:
            g = place[i]
            for j in n.inputs:
                if place[j] != g and (j, g) not in edge_cache:
                    words = dag.nodes[j].shape[0] * dag.nodes[j].shape[1]
                    dt, pat = transfer_time(words, place[j], g, mesh)
                    e = Edge(j, place[j], g, words, t_end[j], t_end[j] + dt, pat)
                    edge_cache[(j, g)] = e
                    md.edges.append(e)
            start = max(ready_time(i), gfree.get(g, 0.0))
            dims = [dag.nodes[j].shape for j in n.inputs]
            md.t_start[i] = start
            t_end[i] = start + kernel_time(n.op, dims, g, mesh)
            gfree[g] = t_end[i]
        pending.remove(i)
    return md


# ----------------------------------------------------------------------------
# Group-level locality simulation (a group may only read tiles it holds or received)
# ----------------------------------------------------------------------------
class LocalityError(Exception):
    pass


def simulate2(md: MappedDAG2, leaves: Dict[str, np.ndarray]) -> np.ndarray:
    dag = md.dag
    mem: Dict[Group, Dict[int, np.ndarray]] = {}
    delivered = {(e.tile, e.dst) for e in md.edges}
    val: Dict[int, np.ndarray] = {}

    def get(g, i):
        if i in mem.get(g, {}):
            return mem[g][i]
        if (i, g) in delivered and i in mem.get(md.place[i], {}):
            mem.setdefault(g, {})[i] = mem[md.place[i]][i]
            return mem[g][i]
        raise LocalityError(f"group {g} reads tile {i} held by {md.place[i]} with no edge")

    for i in sorted(dag.topo(), key=lambda k: (md.t_start[k], k)):
        n = dag.nodes[i]; g = md.place[i]
        if n.op == "LEAF":
            v = np.asarray(leaves[n.name], dtype=float)
        elif n.op in TILE_OPS:
            a = [get(g, j) for j in n.inputs]
            v = {"TRSM": lambda: np.linalg.solve(a[0], a[1]), "INV": lambda: np.linalg.inv(a[0]),
                 "GEMM": lambda: a[0] @ a[1], "ADD": lambda: a[0] + a[1],
                 "SUB": lambda: a[0] - a[1], "NEG": lambda: -a[0]}[n.op]()
        else:
            a = [val[j] for j in n.inputs]
            if n.op == "VSTACK":
                v = np.vstack(a)
            elif n.op == "LBLOCK":
                A, C, D = a; v = np.block([[A, np.zeros((A.shape[0], D.shape[1]))], [C, D]])
            else:
                A, B, C, D = a; v = np.block([[A, B], [C, D]])
        if n.op in TILE_OPS or n.op == "LEAF":
            mem.setdefault(g, {})[i] = v
        val[i] = v
    return val[dag.root]
