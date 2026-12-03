"""
IR 2: mapped DAG (mapping layer, hardware-specific).

Borrowed from:
  * ScaLAPACK / SUMMA  -- a LAYOUT FUNCTION (tile coordinate -> PE), not per-node labels
  * Legion              -- the mapper is a separate object from the algorithm DAG
  * PaRSEC              -- "owner computes" placement + explicit data-movement edges
  * polyhedral          -- a static time step per task (valid here: WSE has no dynamic
                           scheduling, no caches, static routing)

A mapped DAG = tile-level DAG + for each tile op: (pe, t_start, t_end)
                               + for each consumed input not resident on `pe`: a CommEdge
                                 (src pe -> dst pe, hops, words, pattern)
What this version deliberately leaves out (later work): fused compute on edges,
row/column broadcasts (every edge is point-to-point), PE-internal loop structure.
"""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from dag import DAG, Node, TILE_OPS

PE = Tuple[int, int]


@dataclass
class Mesh:
    P: int                 # rows of PEs
    Q: int                 # cols of PEs
    alpha: float = 1.0     # per-hop latency
    beta: float = 0.01     # per-word transfer time
    gamma: float = 0.001   # per-flop compute time
    mem_tiles: int = 10**9 # capacity in tiles (resident-tile upper bound check)

    def hops(self, a: PE, b: PE) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass
class CommEdge:
    tile: int          # dag node id of the tile being moved
    src: PE
    dst: PE
    hops: int
    words: int
    t_send: float
    t_arrive: float
    pattern: str = "p2p"


@dataclass
class MappedDAG:
    dag: DAG
    mesh: Mesh
    place: Dict[int, PE]                      # tile node -> PE where it is produced / lives
    t_start: Dict[int, float] = field(default_factory=dict)
    t_end: Dict[int, float] = field(default_factory=dict)
    edges: List[CommEdge] = field(default_factory=list)

    # ---- metrics (the alpha-beta-gamma accounting the cost model will refine) ----
    def metrics(self) -> dict:
        order = self.dag.topo()
        msgs = len(self.edges)
        hop_msgs = sum(e.hops for e in self.edges)
        words = sum(e.words for e in self.edges)
        flops = sum(self.dag.flops(i) for i in order)
        makespan = max(self.t_end.values()) if self.t_end else 0.0
        resident: Dict[PE, int] = {}
        for i in order:
            resident[self.place[i]] = resident.get(self.place[i], 0) + 1
        for e in self.edges:
            resident[e.dst] = resident.get(e.dst, 0) + 1
        busy = {}
        for i in order:
            if self.dag.nodes[i].op in TILE_OPS:
                busy[self.place[i]] = busy.get(self.place[i], 0.0) + (self.t_end[i] - self.t_start[i])
        return {"messages": msgs, "hop_messages": hop_msgs, "words": words,
                "flops": flops, "makespan": makespan,
                "max_resident_tiles": max(resident.values()),
                "max_pe_busy": max(busy.values()) if busy else 0.0,
                "pes_used": len({self.place[i] for i in order})}


# ----------------------------------------------------------------------------
# Layouts (tile coordinate -> PE).  Only leaves carry coordinates; the placement
# rule for computed tiles is "owner of the FIRST operand computes".
# ----------------------------------------------------------------------------
def layout_2d_cyclic(mesh: Mesh) -> Callable[[Node], PE]:
    """matrix tile (i,j) -> (i mod P, j mod Q); vector tile i -> (i mod P, 0)."""
    def f(n: Node) -> PE:
        i, j = n.coord
        return (i % mesh.P, j % mesh.Q)
    return f


def layout_1d_row(mesh: Mesh) -> Callable[[Node], PE]:
    """whole block-row i on PE (i mod P, 0): the classic row-distributed TRSM."""
    def f(n: Node) -> PE:
        i, _ = n.coord
        return (i % mesh.P, 0)
    return f


# ----------------------------------------------------------------------------
# Mapper + list scheduler
# ----------------------------------------------------------------------------
def map_dag(dag: DAG, mesh: Mesh, layout: Callable[[Node], PE]) -> MappedDAG:
    assert dag.is_tile_level(), "map_dag needs a tile-level DAG (run dag.lower first)"
    place: Dict[int, PE] = {}
    order = dag.topo()
    # 1. placement: leaves by layout, computed tiles at owner of first operand,
    #    structural nodes have no location (they are views); carry the first child's.
    for i in order:
        n = dag.nodes[i]
        if n.op == "LEAF":
            place[i] = layout(n)
        else:
            place[i] = place[n.inputs[0]]
    md = MappedDAG(dag, mesh, place)
    # 2. scheduling: list schedule in topological order; per-PE serial execution.
    pe_free: Dict[PE, float] = {}
    for i in order:
        n = dag.nodes[i]
        if n.op == "LEAF":
            md.t_start[i] = md.t_end[i] = 0.0
            continue
        if n.op not in TILE_OPS:               # structural: no time, no location of its own
            md.t_start[i] = md.t_end[i] = max(md.t_end[j] for j in n.inputs)
            continue
        pe = place[i]
        ready = 0.0
        for j in n.inputs:
            src = place[j]
            if src == pe:
                ready = max(ready, md.t_end[j])
            else:
                h = mesh.hops(src, pe)
                w = dag.nodes[j].shape[0] * dag.nodes[j].shape[1]
                t_arr = md.t_end[j] + h * mesh.alpha + w * mesh.beta
                md.edges.append(CommEdge(j, src, pe, h, w, md.t_end[j], t_arr))
                ready = max(ready, t_arr)
        start = max(ready, pe_free.get(pe, 0.0))
        end = start + dag.flops(i) * mesh.gamma
        md.t_start[i], md.t_end[i] = start, end
        pe_free[pe] = end
    return md


# ----------------------------------------------------------------------------
# Verifier: executes the mapped DAG on a simulated mesh where a PE can only read
# tiles that are resident in ITS OWN memory. Any missing edge -> error.
# ----------------------------------------------------------------------------
class LocalityError(Exception):
    pass


def simulate(md: MappedDAG, leaves: Dict[str, np.ndarray]) -> np.ndarray:
    dag, mesh = md.dag, md.mesh
    mem: Dict[PE, Dict[int, np.ndarray]] = {}
    # deliveries indexed by (tile, dst)
    delivered = {(e.tile, e.dst) for e in md.edges}
    val: Dict[int, np.ndarray] = {}

    def put(pe, i, v):
        mem.setdefault(pe, {})[i] = v

    def get(pe, i):
        if i in mem.get(pe, {}):
            return mem[pe][i]
        if (i, pe) in delivered:
            # a comm edge exists: data moves from its producer's PE
            src = md.place[i]
            if i not in mem.get(src, {}):
                raise LocalityError(f"tile {i} not yet resident at its producer {src}")
            put(pe, i, mem[src][i])
            return mem[pe][i]
        raise LocalityError(f"PE {pe} reads tile {i} ({dag.pretty(i)[:40]}) "
                            f"which is at {md.place[i]} with no comm edge")

    for i in sorted(dag.topo(), key=lambda k: (md.t_start[k], k)):
        n = dag.nodes[i]
        pe = md.place[i]
        if n.op == "LEAF":
            v = np.asarray(leaves[n.name], dtype=float)
            put(pe, i, v); val[i] = v; continue
        if n.op in TILE_OPS:
            a = [get(pe, j) for j in n.inputs]
            if n.op == "TRSM":
                v = np.linalg.solve(a[0], a[1])
            elif n.op == "INV":
                v = np.linalg.inv(a[0])
            elif n.op == "GEMM":
                v = a[0] @ a[1]
            elif n.op == "ADD":
                v = a[0] + a[1]
            elif n.op == "SUB":
                v = a[0] - a[1]
            elif n.op == "NEG":
                v = -a[0]
            put(pe, i, v); val[i] = v
        else:  # structural: assemble from children values (a view, no data movement)
            a = [val[j] for j in n.inputs]
            if n.op == "VSTACK":
                v = np.vstack(a)
            elif n.op == "LBLOCK":
                A, C, D = a
                v = np.block([[A, np.zeros((A.shape[0], D.shape[1]))], [C, D]])
            else:
                A, B, C, D = a
                v = np.block([[A, B], [C, D]])
            val[i] = v
    # capacity check
    worst = max(len(t) for t in mem.values())
    if worst > mesh.mem_tiles:
        raise LocalityError(f"PE memory exceeded: {worst} tiles > {mesh.mem_tiles}")
    return val[dag.root]
