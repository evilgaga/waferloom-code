"""Fabric allocation + consistency check between the per-PE programs and the router tables."""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
from typing import Dict, Tuple, List
import sys
sys.path.insert(0, _ROOT)
import fabric as F
from expand import Expanded

DIR = {"EAST": "E", "WEST": "W", "NORTH": "N", "SOUTH": "S"}


def allocate(ex: Expanded) -> Tuple[F.Fabric, Dict[str, int], Dict]:
    """returns the fabric, a map stream-name -> color id, and the allocation summary."""
    f = F.Fabric(ex.point.h, ex.point.w)
    res = f.allocate([ex.streams], auto_split=False)
    assert res["ok"], res
    color_of: Dict[str, int] = {}
    for c in f.colors:
        for names in c.names:
            for nm in names:
                color_of[nm] = c.cid
    return f, color_of, res


def check(ex: Expanded, f: F.Fabric, color_of: Dict[str, int]) -> List[str]:
    """every send must have a route rx RAMP -> tx dir at the sender; every receive a route
    rx dir -> tx RAMP at the receiver, on the stream's color."""
    problems = []
    table = {}
    for c in f.colors:
        for pos, tbl in enumerate(c.positions):
            for pe, (rx, tx) in tbl.items():
                table[(pe, c.cid)] = (rx, tx)
    for pe, prog in ex.programs.items():
        for s, st in enumerate(prog.steps):
            for stream, direction, words, buf in st.sends:
                cid = color_of[stream]
                rx, tx = table.get((pe, cid), (frozenset(), frozenset()))
                if "RAMP" not in rx or DIR[direction] not in tx:
                    problems.append(f"PE {pe} step {s}: send on {stream} (color {cid}) to {direction} has no route rx={set(rx)} tx={set(tx)}")
            for stream, words, buf in st.recvs:
                cid = color_of[stream]
                rx, tx = table.get((pe, cid), (frozenset(), frozenset()))
                if "RAMP" not in tx:
                    problems.append(f"PE {pe} step {s}: receive on {stream} (color {cid}) is not delivered to RAMP (rx={set(rx)} tx={set(tx)})")
    return problems
