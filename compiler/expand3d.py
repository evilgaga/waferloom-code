"""Milestone 2: the 3D family with local layers and the cross-layer reduce-scatter, expanded to
per-PE programs with PHASES (one per axis) and the fabric's switch positions."""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import sys
sys.path.insert(0, _ROOT)
import fabric as F
from ir_point import IRPoint
from expand import PEStep, PEProgram, Expanded

PE = Tuple[int, int]


@dataclass
class Phase:
    name: str
    steps: Dict[PE, List[PEStep]]              # per-PE sub-steps of this phase
    streams: List[Tuple[str, F.Stream]]       # concurrent streams of the phase
    bundles: list = field(default_factory=list)   # atomic groups of streams (one per chain)


@dataclass
class Expanded3D:
    point: IRPoint
    phases: List[Phase]
    layer_of: Dict[PE, Tuple[int, int]]
    tile: Tuple[int, int, int]


def layer_members(h, w, c_r, c_c, layout):
    """for each PE: its layer (lr, lc), its in-layer position (il, jl), and the physical
    partners along the layer-row axis (same il, jl; all lc) and layer-col axis."""
    h_l, w_l = h // c_r, w // c_c
    info = {}
    for y in range(h):
        for x in range(w):
            if layout == "blocked":
                lr, lc, il, jl = y // h_l, x // w_l, y % h_l, x % w_l
                row_partners = [jl + q * w_l for q in range(c_c)]
                col_partners = [il + q * h_l for q in range(c_r)]
            else:
                lr, lc, il, jl = y % c_r, x % c_c, y // c_r, x // c_c
                row_partners = [jl * c_c + q for q in range(c_c)]
                col_partners = [il * c_r + q for q in range(c_r)]
            info[(y, x)] = (lr, lc, il, jl, row_partners, col_partners)
    return info


def rs_chain_program(members: List[int], me_idx: int, words_chunk: int, axis: str, line: int,
                     fwd_names: Dict[int, str], bwd_names: Dict[int, str]) -> List[PEStep]:
    """reduce-scatter over a chain of c members by pipelined forward and backward partial sums:
    chunk q (owned by member q) accumulates forward from members < q and backward from members > q.
    member i sends chunk q forward at sub-step i + q - 1 (q > i) and backward at sub-step
    (c-1-i) + (c-1-q) - 1 (q < i); receives correspondingly from its neighbours."""
    c = len(members)
    nsub = 2 * c - 3 if c > 1 else 0
    steps = [PEStep() for _ in range(max(0, nsub))]
    i = me_idx
    for q in range(c):
        if q > i:
            r = i + q - 1
            steps[r].sends.append((fwd_names[i], "EAST" if axis == "row" else "SOUTH", words_chunk, f"P{q}"))
        if q < i:
            r = (c - 1 - i) + (c - 1 - q) - 1
            steps[r].sends.append((bwd_names[i - 1], "WEST" if axis == "row" else "NORTH", words_chunk, f"P{q}"))
        if q >= i and i > 0:                     # receive forward partial of chunk q from i-1
            r = (i - 1) + q - 1
            if 0 <= r < nsub:
                steps[r].recvs.append((fwd_names[i - 1], words_chunk, f"P{q}"))
                steps[r].compute.append(("add_chunk", {"chunk": q}))
        if q <= i and i < c - 1:                 # receive backward partial of chunk q from i+1
            r = (c - 1 - (i + 1)) + (c - 1 - q) - 1
            if 0 <= r < nsub:
                steps[r].recvs.append((bwd_names[i], words_chunk, f"P{q}"))
                steps[r].compute.append(("add_chunk", {"chunk": q}))
    return steps


def expand_3d_local(pt: IRPoint) -> Expanded3D:
    h, w = pt.h, pt.w
    c_r, c_c, layout = pt.params["c_r"], pt.params["c_c"], pt.params.get("layout", "interleaved")
    m, k, n = pt.params["m"], pt.params["k"], pt.params["n"]
    c = c_r * c_c
    h_l, w_l = h // c_r, w // c_c
    bm, bn, kl = m // h_l, n // w_l, k // c
    info = layer_members(h, w, c_r, c_c, layout)
    layer_of = {pe: (v[0], v[1]) for pe, v in info.items()}
    # phase 0: local GEMM on the k-slab, no communication
    p0 = Phase("local", {pe: [PEStep(compute=[("gemm_slab", {"bm": bm, "kl": kl, "bn": bn})])] for pe in info}, [])
    phases = [p0]
    tile_words = bm * bn
    for axis, nparts in (("row", c_c), ("col", c_r)):
        if nparts == 1:
            continue
        steps_by_pe: Dict[PE, List[PEStep]] = {}
        streams: List[Tuple[str, F.Stream]] = []
        bundles: List[Tuple[str, list]] = []
        done_lines = set()
        for pe, (lr, lc, il, jl, rp, cp) in info.items():
            members = rp if axis == "row" else cp
            line = pe[0] if axis == "row" else pe[1]
            key = (line, tuple(members))
            if key not in done_lines:
                done_lines.add(key)
                fwd = F.chain_streams(h, w, axis, line, members, backward=False, tag=f"rs{axis}-m{members[0]}")
                bwd = F.chain_streams(h, w, axis, line, members, backward=True, tag=f"rs{axis}-m{members[0]}")
                streams += fwd + bwd
                bundles.append((f"chain-{axis}{line}-m{members[0]}", fwd + bwd))
            # names of the link classes this PE uses (unique per line and member group)
            fwd = [nm for nm, st in streams if nm.startswith(f"rs{axis}-m{members[0]}-{axis}{line}-f")]
            bwd = [nm for nm, st in streams if nm.startswith(f"rs{axis}-m{members[0]}-{axis}{line}-b")]
            # map link index -> class name by looking at which class contains the link's source route
            def link_class(classes, src_phys, tx_dir):
                for nm, st in [(nm, st) for nm, st in streams if nm in classes]:
                    r = st.get((line, src_phys) if axis == "row" else (src_phys, line))
                    if r and "RAMP" in r[0] and tx_dir in r[1]:
                        return nm
                raise KeyError((src_phys, tx_dir))
            fwd_dir = "E" if axis == "row" else "S"; bwd_dir = "W" if axis == "row" else "N"
            fwd_names = {kk: link_class(fwd, members[kk], fwd_dir) for kk in range(len(members) - 1)}
            bwd_names = {kk: link_class(bwd, members[kk + 1], bwd_dir) for kk in range(len(members) - 1)}
            me = members.index(pe[1] if axis == "row" else pe[0])
            chunk = tile_words // nparts
            steps_by_pe[pe] = rs_chain_program(members, me, chunk, axis, line, fwd_names, bwd_names)
        ph = Phase(f"reduce-scatter-{axis}", steps_by_pe, streams); ph.bundles = bundles
        phases.append(ph)
        tile_words = tile_words // nparts
    return Expanded3D(pt, phases, layer_of, (bm, kl, bn))
