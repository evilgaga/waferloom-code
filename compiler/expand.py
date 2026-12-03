"""Schedule expansion: an IR point -> a per-PE program (the compiler's middle representation).

PEProgram step = { "compute": [(op, args)], "sends": [(color, direction, words, buffer)],
                   "recvs": [(color, words, buffer)], "switch": [color...] }
Everything here is still syntax-free; emit_csl turns it into CSL.
"""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any
import sys
sys.path.insert(0, _ROOT)
import schedule_v4 as S4
import fabric as F
from ir_point import IRPoint

PE = Tuple[int, int]


@dataclass
class PEStep:
    compute: List[Tuple[str, Dict[str, Any]]] = field(default_factory=list)
    sends: List[Tuple[str, str, int, str]] = field(default_factory=list)     # (stream, direction, words, buffer)
    recvs: List[Tuple[str, int, str]] = field(default_factory=list)          # (stream, words, buffer)
    # streaming forms (stream_fuse): the receive is consumed from the input queue by a DSD op instead of landing
    recvadds: List[Tuple[str, int, str]] = field(default_factory=list)       # (stream, words, accumulator buffer):  Y += fabin
    addfwds: List[Tuple[str, str, str, int, str]] = field(default_factory=list)  # (in stream, out stream, direction, words, Y buffer): fabout = fabin + Y
    recvstreams: List[Tuple[str, int, str]] = field(default_factory=list)    # (stream, words, block): consumed later by a tile kernel straight from the queue
    rx_order: List[str] = field(default_factory=list)                         # every receive of the sub-step (plain or streaming) in the senders' order
    # (2026-12-01, double tree: two streams of one sender on one colour in one step, one landing and one addfwd,
    #  were consumed in list order, recvadds before addfwds, so the receiver read the wrong payload.  The program
    #  must post the receives of a queue in the order the sender posts them; program_df sorts by rx_order.)


@dataclass
class PEProgram:
    pe: PE
    ring_row: int                 # ring position along the row axis
    ring_col: int
    steps: List[PEStep] = field(default_factory=list)
    buffers: Dict[str, int] = field(default_factory=dict)                     # name -> words


@dataclass
class Expanded:
    point: IRPoint
    programs: Dict[PE, PEProgram]
    streams: List[Tuple[str, F.Stream]]       # concurrent streams of one step (for fabric)
    tile: Tuple[int, int, int]                # (bm, bk, bn) local tile dims
    steps: int


def expand_circulation(pt: IRPoint) -> Expanded:
    """stationary-C compute-shift GEMM, K = max(h,w) blocks, d=1, sigma=1 (Cannon/MeshGEMM)."""
    h, w = pt.h, pt.w
    m, k, n = pt.params["m"], pt.params["k"], pt.params["n"]
    place = pt.params.get("placement", "interleave")
    K = max(h, w)
    assert h == w, "milestone 1: square group"
    S = S4.circulation(h, w, K, 1, 1, 1, 1, 1, 1, place, place)
    ok, why = S.verify()
    assert ok, why
    pr = S4.interleave(w) if place == "interleave" else S4.identity(w)
    pc = S4.interleave(h) if place == "interleave" else S4.identity(h)
    bm, bk, bn = m // h, k // K, n // w
    wA, wB = bm * bk, bk * bn
    # physical PE (i, j) hosts ring positions: its logical (ring) indices are the inverse placements
    inv_r = {pr[r]: r for r in range(w)}
    inv_c = {pc[r]: r for r in range(h)}
    streams_all = F.shift_streams(h, w, "row", pr) + F.shift_streams(h, w, "col", pc)
    programs: Dict[PE, PEProgram] = {}
    for y in range(h):
        for x in range(w):
            rr, rc = inv_r[x], inv_c[y]
            prog = PEProgram((y, x), rr, rc)
            prog.buffers = {"A0": wA, "A1": wA, "B0": wB, "B1": wB, "C": bm * bn}
            # which stream class carries this PE's send and receive on each axis: look it up in
            # the fabric's streams (a PE is the source of exactly one message per axis and the
            # sink of exactly one)
            nxt_x = pr[(rr + 1) % w]; nxt_y = pc[(rc + 1) % h]
            dir_x = "EAST" if nxt_x > x else "WEST"
            dir_y = "SOUTH" if nxt_y > y else "NORTH"
            send_row = recv_row = send_col = recv_col = None
            for name, st in streams_all:
                route = st.get((y, x))
                if route is None: continue
                rx, tx = route
                if name.startswith("row"):
                    if "RAMP" in rx: send_row = name
                    if "RAMP" in tx: recv_row = name
                else:
                    if "RAMP" in rx: send_col = name
                    if "RAMP" in tx: recv_col = name
            assert None not in (send_row, recv_row, send_col, recv_col), (y, x, send_row, recv_row, send_col, recv_col)
            for s in range(S.steps):
                cur = s % 2; nxt = 1 - cur
                st = PEStep()
                st.compute.append(("gemm_tile", {"A": f"A{cur}", "B": f"B{cur}", "C": "C", "bm": bm, "bk": bk, "bn": bn}))
                if s + 1 < S.steps:
                    st.sends.append((send_row, dir_x, wA, f"A{cur}"))
                    st.sends.append((send_col, dir_y, wB, f"B{cur}"))
                    st.recvs.append((recv_row, wA, f"A{nxt}"))
                    st.recvs.append((recv_col, wB, f"B{nxt}"))
                prog.steps.append(st)
            programs[(y, x)] = prog
    return Expanded(pt, programs, streams_all, (bm, bk, bn), S.steps)


def expand(pt: IRPoint) -> Expanded:
    if pt.family == "circulation":
        return expand_circulation(pt)
    raise NotImplementedError(pt.family)
