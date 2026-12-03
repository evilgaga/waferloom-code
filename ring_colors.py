"""
Colour time-multiplexing by ring switches (design 2026-11-27, docs/color_ring_design.md).

A full-line flood stream (source rx RAMP -> tx {E, W}; west PEs rx E -> tx {W, RAMP}; east PEs rx W -> tx {E, RAMP};
ends sink) puts EVERY PE of the line on the stream, so the in-band SWITCH_ADV that closes it advances every PE of the
line exactly once.  With the WSE-3 4-position ring, the route a PE holds after k advances is ring[k mod 4]; a PE's
route on such a stream depends only on where the source is relative to it, so a colour can carry on one line any
source sequence that is 4-periodic: a ring of up to 4 sources per (colour, line).  Colour ids are per-PE routes,
so the same colour serves every line at once.  This file is the allocator and the count: how many colours a
schedule needs under this scheme (vs per-source colours h + w, or the static-segments count that overflowed).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler"))
from typing import Dict, List, Tuple

RING = 4


def line_streams(S):
    """per DF step: the (axis, line, source index, dests) streams the step's comms need, with anchors for
    comms whose destinations leave the source's row and column (row cast to the anchor column, then column cast)"""
    phases = []
    for st in S.steps:
        row_phase: Dict[Tuple, set] = {}; col_phase: Dict[Tuple, set] = {}
        for blk, src, axis, dests in st.comms:
            if axis == "row":
                row_phase.setdefault(("row", src[0], src[1]), set()).update(d[1] for d in dests)
            else:
                col_phase.setdefault(("col", src[1], src[0]), set()).update(d[0] for d in dests)
        phases.append([(k, v) for k, v in row_phase.items()] + [(k, v) for k, v in col_phase.items()])
    return phases


class RingColor:
    def __init__(self, cid):
        self.cid = cid
        self.ring: Dict[Tuple[str, int], List[int]] = {}      # (axis, line) -> ring of sources (<= RING)
        self.count: Dict[Tuple[str, int], int] = {}           # (axis, line) -> streams carried so far
        self.busy: set = set()                                # (axis, line) busy in the current phase

    def can_take(self, axis, line, src):
        if (axis, line) in self.busy: return False
        r = self.ring.get((axis, line), []); k = self.count.get((axis, line), 0)
        slot = k % RING
        return (slot < len(r) and r[slot] == src) or (slot == len(r) and len(r) < RING)

    def take(self, axis, line, src):
        r = self.ring.setdefault((axis, line), []); k = self.count.get((axis, line), 0)
        if k % RING == len(r): r.append(src)
        self.count[(axis, line)] = k + 1; self.busy.add((axis, line))


def allocate(phases, budget=21):
    """first-fit over phases, colours dedicated to one axis (a PE has ONE physical ring per colour, and it sits on
    one row and one column: sharing a colour between the axes would mix two source sequences in one ring).
    Returns (ok, colours, per-colour rings, max concurrent colours bound on one PE in a phase, why)"""
    colors: List[RingColor] = []; assign = {}
    conc = 0
    for pi, phase in enumerate(phases):
        for c in colors: c.busy.clear()
        used_on_pe: Dict[Tuple[int, int], set] = {}
        for (axis, line, src), dests in phase:
            tgt = next((c for c in colors if c.axis == axis and c.can_take(axis, line, src)), None)
            if tgt is None:
                if len(colors) >= budget: return False, len(colors), colors, conc, f"out of colours at phase {pi} ({axis} {line} src {src})"
                tgt = RingColor(len(colors)); tgt.axis = axis; colors.append(tgt)
            tgt.take(axis, line, src); assign[(pi, axis, line, src)] = tgt.cid
        # concurrency: colours bound on a PE in this phase (one input queue each) -- a row PE listens on its row's
        # colours, a column PE on its column's
        for (axis, line, src), dests in phase:
            cid = assign[(pi, axis, line, src)]
            pes = [(line, x) for x in range(S_W)] if axis == "row" else [(y, line) for y in range(S_H)]
            for pe in pes: used_on_pe.setdefault(pe, set()).add(cid)
        conc = max([conc] + [len(v) for v in used_on_pe.values()])
    return True, len(colors), colors, conc, ""


S_H = S_W = 8

if __name__ == "__main__":
    import blockdag as BD, dataflow as DF, expand_df as XD, fabric as F
    F.set_arch("wse3-hw")
    print(f"{'program':28s} {'steps':>5s} {'per-source':>10s} {'segments':>10s} {'ring':>6s} {'queues/PE':>9s}")
    for alg, nb, place in (("chol", 16, "cyclic"), ("chol", 16, "mirror_band"), ("chol", 32, "cyclic"), ("chol", 32, "mirror_band"),
                           ("lu", 16, "cyclic"), ("lu", 16, "mirror_band"), ("lu", 32, "cyclic"), ("gemm", 16, "cyclic"), ("trsm", 16, "cyclic")):
        g = {"chol": BD.cholesky_dag, "lu": BD.lu_dag, "trsm": lambda nb, b: BD.trsm_dag(nb, nb, b)}.get(alg, lambda nb, b: BD.gemm_dag(nb, nb, nb, b))(nb, 8)
        S = BD.schedule(g, 8, 8, DF.placement(place, 8, 8, nb), 8); S_H, S_W = S.h, S.w
        try:
            ex = XD.expand_dataflow_segments(S, dynamic_queues=True); ok, res, _ = XD.validate(ex, verbose=False); seg = str(res["colors"]) if ok else "FAIL"
        except AssertionError as e: seg = "FAIL"
        ok, n, colors, conc, why = allocate(line_streams(S))
        print(f"{alg + ' nb=' + str(nb) + ' ' + place:28s} {len(S.steps):5d} {S.h + S.w:10d} {seg:>10s} {str(n) if ok else 'FAIL ' + why[:30]:>6s} {conc:9d}")


# ---------------------------------------------------------------------------------------------------------------
# RingFabric: the allocator above expressed as a fabric.SwitchFabric (so emit_interp / interp_numpy / fabsim consume
# it unchanged): colours are SwitchColors with <= 4 positions per PE (the ring), axis-dedicated, positions padded to
# 4 by repeating the last route (never reached: a (colour, line) wraps only once it holds 4 distinct sources).
# ---------------------------------------------------------------------------------------------------------------
import fabric as F


def _axis_line_src(stream):
    pes = list(stream); src = next(pe for pe, (rx, tx) in stream.items() if F.RAMP in rx)
    axis = "row" if all(pe[0] == pes[0][0] for pe in pes) else "col"
    line = src[0] if axis == "row" else src[1]; idx = src[1] if axis == "row" else src[0]
    return axis, line, idx, src


class RingSwitchColor(F.SwitchColor):
    def __init__(self, cid, axis):
        super().__init__(cid); self.axis = axis; self.ring = {}; self.count = {}

    def can_place_ring(self, axis, line, idx):
        if axis != self.axis: return False
        r = self.ring.get(line, []); k = self.count.get(line, 0); slot = k % RING
        return (slot < len(r) and r[slot] == idx) or (slot == len(r) and len(r) < RING)

    def place_ring(self, stream, axis, line, idx, phase, name):
        r = self.ring.setdefault(line, []); k = self.count.get(line, 0)
        if k % RING == len(r): r.append(idx)
        self.count[line] = k + 1
        for pe, route in stream.items():
            pos = self.positions.setdefault(pe, [])
            if k % RING == len(pos): pos.append(route)
            else: assert pos[k % RING] == route, (pe, k, route, pos)
            self.last_stream[pe] = stream
        self.uses.append((phase, name))


class RingFabric(F.SwitchFabric):
    def allocate(self, phases):
        for pi, phase in enumerate(phases):
            busy = set(); placed = []
            for name, stream in phase:
                axis, line, idx, src = _axis_line_src(stream)
                target = next((c for c in self.colors if isinstance(c, RingSwitchColor) and (c.cid, line) not in busy and c.can_place_ring(axis, line, idx)), None)
                if target is None:
                    if len(self.colors) >= self.budget:
                        return {"ok": False, "why": f"out of colours at phase {pi} ({name})", "colors": len(self.colors)}
                    target = RingSwitchColor(len(self.colors), axis); self.colors.append(target)
                target.place_ring(stream, axis, line, idx, pi, name); self.color_of[name] = target.cid
                busy.add((target.cid, line)); placed.append((target, stream))
            snap = {}
            for c in self.colors:
                for pe, pos in c.positions.items(): snap.setdefault(pe, {})[c.cid] = c.advances.get(pe, 0)
            self.position_at[pi] = snap
            for c, st in placed: c.close(st)
        # queue bound: colours a PE listens on in one phase (its row's + its column's)
        maxq = 0; total = {}
        for pi, phase in enumerate(phases):
            per_pe = {}
            for name, stream in phase:
                for pe in stream:
                    per_pe.setdefault(pe, set()).add(self.color_of[name]); total.setdefault(pe, set()).add(self.color_of[name])
            maxq = max([maxq] + [len(v) for v in per_pe.values()])
        self.max_colors_pe = max([0] + [len(v) for v in total.values()])
        for c in self.colors:
            for pe, pos in c.positions.items():
                while len(pos) < RING: pos.append(pos[-1])
        return {"ok": True, "colors": len(self.colors), "row_colors": sum(1 for c in self.colors if c.axis == "row"),
                "col_colors": sum(1 for c in self.colors if c.axis == "col"), "max_queues": maxq, "max_colors_pe": self.max_colors_pe,
                "max_positions": max((len(p) for c in self.colors for p in c.positions.values()), default=0)}
