"""Numerical reference: execute the per-PE programs in numpy (tile GEMMs + the data movement
implied by sends/receives through the ring) and compare with A @ B."""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import numpy as np
from typing import Dict, Tuple
from expand import Expanded
import sys
sys.path.insert(0, _ROOT)
import schedule_v4 as S4


def run_reference(ex: Expanded, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    pt = ex.point
    h, w = pt.h, pt.w
    m, k, n = pt.params["m"], pt.params["k"], pt.params["n"]
    bm, bk, bn = ex.tile
    K = max(h, w)
    place = pt.params.get("placement", "interleave")
    S = S4.circulation(h, w, K, 1, 1, 1, 1, 1, 1, place, place)
    S._build()
    C = np.zeros((m, n), dtype=A.dtype)
    # initial holdings: PE(i,j) holds A block (i, t) and B block (t, j) for t in its step-0 sets
    for s in range(S.steps):
        for i in range(h):
            for j in range(w):
                for t in S.comp(s, i, j):
                    C[i*bm:(i+1)*bm, j*bn:(j+1)*bn] += A[i*bm:(i+1)*bm, t*bk:(t+1)*bk] @ B[t*bk:(t+1)*bk, j*bn:(j+1)*bn]
    return C


def initial_tiles(ex: Expanded, A: np.ndarray, B: np.ndarray) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
    """the A and B tiles each PHYSICAL PE (y, x) must hold before step 0.  The schedule's
    holdings are indexed by ring positions (i, j); the physical PE of ring position (i, j) is
    (pc[i], pr[j]) under the placements -- this is the skew-vs-ring bug found on the SDK run."""
    pt = ex.point; h, w = pt.h, pt.w
    bm, bk, bn = ex.tile; K = max(h, w)
    place = pt.params.get("placement", "interleave")
    S = S4.circulation(h, w, K, 1, 1, 1, 1, 1, 1, place, place); S._build()
    pr = S4.interleave(w) if place == "interleave" else S4.identity(w)
    pc = S4.interleave(h) if place == "interleave" else S4.identity(h)
    out = {}
    for i in range(h):
        for j in range(w):
            (tA,) = tuple(S.A(0, i, j)); (tB,) = tuple(S.B(0, i, j))
            # C block of ring position (i, j) is C[i, j] (stationary C): the PE at (pc[i], pr[j]) owns it
            out[(pc[i], pr[j])] = (A[i*bm:(i+1)*bm, tA*bk:(tA+1)*bk], B[tB*bk:(tB+1)*bk, j*bn:(j+1)*bn])
    return out


def execute_physical(ex: Expanded, f, color_of, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """END-TO-END PHYSICAL CHECK: run the per-PE programs on physical PEs with the initial tiles
    the host would load, moving real tile data along the generated routes (fabsim), and
    assemble C from where each physical PE's C tile belongs (ring position -> block index)."""
    import fabsim
    pt = ex.point; h, w = pt.h, pt.w
    bm, bk, bn = ex.tile
    tiles = initial_tiles(ex, A, B)
    buf = {pe: {"A0": tA.copy(), "B0": tB.copy(), "A1": np.zeros_like(tA), "B1": np.zeros_like(tB), "C": np.zeros((bm, bn), A.dtype)}
           for pe, (tA, tB) in tiles.items()}
    tbl = fabsim.route_table(f)
    for s in range(ex.steps):
        delivered = {}
        for pe, prog in ex.programs.items():
            st = prog.steps[s]
            buf[pe]["C"] += buf[pe][st.compute[0][1]["A"]] @ buf[pe][st.compute[0][1]["B"]]
            for stream, direction, words, bufname in st.sends:
                dl = fabsim.inject(tbl, h, w, pe, color_of[stream], fabsim.DIR[direction], (stream, bufname, buf[pe][bufname].copy()))
                for d, pl in dl.items():
                    delivered.setdefault(d, []).extend(pl)
        for pe, prog in ex.programs.items():
            st = prog.steps[s]
            for stream, words, bufname in st.recvs:
                got = [p for p in delivered.get(pe, []) if p[0] == stream]
                assert len(got) == 1, (pe, s, stream, len(got))
                buf[pe][bufname] = got[0][2]
    C = np.zeros((pt.params["m"], pt.params["n"]), A.dtype)
    for pe, prog in ex.programs.items():
        i, j = prog.ring_col, prog.ring_row
        C[i*bm:(i+1)*bm, j*bn:(j+1)*bn] = buf[pe]["C"]
    return C
