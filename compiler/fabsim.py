"""Fabric simulator (message level, not cycle level): executes the emitted per-PE programs
against the router tables literally -- a wavelet of color c entering a PE from direction d is
delivered to RAMP and/or forwarded to every tx direction of that PE's route for c.  This checks
that the router tables + programs implement the schedule: every PE receives exactly the
payloads the schedule expects, nothing loops, nothing is misdelivered.  Independent of cost."""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
from typing import Dict, Tuple, List, Set
import sys
sys.path.insert(0, _ROOT)
import fabric as F

OPP = {"E": "W", "W": "E", "N": "S", "S": "N"}
MOVE = {"E": (0, 1), "W": (0, -1), "S": (1, 0), "N": (-1, 0)}
DIR = {"EAST": "E", "WEST": "W", "NORTH": "N", "SOUTH": "S"}


def route_table(f: F.Fabric, position: Dict[Tuple[int, int], Dict[int, int]] | None = None):
    """(pe, color) -> (rx, tx) using the given switch position per (pe, color) (default 0)."""
    tbl = {}
    for c in f.colors:
        for pe_pos, pos_tbl in enumerate(c.positions):
            for pe, route in pos_tbl.items():
                p = (position or {}).get(pe, {}).get(c.cid, 0)
                if p == pe_pos:
                    tbl[(pe, c.cid)] = route
    return tbl


def inject(tbl, h, w, src, color, direction, payload, max_hops=4 * (h if False else 64)):
    """send `payload` from src on `color` towards `direction`; returns {pe: [payload]} of RAMP
    deliveries, or raises on a loop / fall-off."""
    delivered: Dict[Tuple[int, int], List] = {}
    frontier = [(src, direction, 0)]
    seen = set()
    while frontier:
        pe, d, hops = frontier.pop()
        dy, dx = MOVE[d]
        nxt = (pe[0] + dy, pe[1] + dx)
        if not (0 <= nxt[0] < h and 0 <= nxt[1] < w):
            raise RuntimeError(f"wavelet of color {color} from {src} fell off the mesh at {pe} going {d}")
        key = (nxt, OPP[d])
        if key in seen:
            raise RuntimeError(f"loop: color {color} from {src} re-enters {nxt} from {OPP[d]}")
        seen.add(key)
        rx, tx = tbl.get((nxt, color), (frozenset(), frozenset()))
        if OPP[d] not in rx:
            raise RuntimeError(f"color {color} from {src}: {nxt} has no rx {OPP[d]} (route rx={set(rx)} tx={set(tx)})")
        for t in tx:
            if t == "RAMP":
                delivered.setdefault(nxt, []).append(payload)
            else:
                frontier.append((nxt, t, hops + 1))
    return delivered


def simulate(ex, f: F.Fabric, color_of: Dict[str, int]) -> List[str]:
    h, w = ex.point.h, ex.point.w
    tbl = route_table(f)
    problems = []
    for s in range(ex.steps):
        expected: Dict[Tuple[int, int], List[Tuple[str, str]]] = {}
        got: Dict[Tuple[int, int], List] = {}
        for pe, prog in ex.programs.items():
            st = prog.steps[s]
            for stream, direction, words, buf in st.sends:
                cid = color_of[stream]
                try:
                    dl = inject(tbl, h, w, pe, cid, DIR[direction], (stream, pe, buf))
                except RuntimeError as e:
                    problems.append(f"step {s}: {e}"); continue
                for d, pl in dl.items():
                    got.setdefault(d, []).extend(pl)
            for stream, words, buf in st.recvs:
                expected.setdefault(pe, []).append(stream)
        # every PE must receive exactly one payload per expected stream, and nothing else
        for pe in set(expected) | set(got):
            exp = sorted(expected.get(pe, []))
            g = sorted(p[0] for p in got.get(pe, []))
            if exp != g:
                problems.append(f"step {s}: PE {pe} expected receives {exp} but got {g}")
        if problems and len(problems) > 10:
            break
    return problems
