"""
Colors as IR objects.

On the WSE a color is a virtual channel; every PE's router holds, per color, a route
{rx: set of input directions, tx: set of output directions}: any wavelet of that color
arriving from an rx direction is forwarded to ALL tx directions (RAMP = this PE's program).
A router can hold up to 4 such routes per color (switch positions), selected by control
wavelets; 24 colors are routable.  Consequences the counts in the cost model were guessing:

  * two message streams on one color conflict at a PE if they need different routes there
    (e.g. "forward W->E" for a pass-through and "deliver W->RAMP" for a sink);
  * a one-hop shift where every PE both sends and receives needs TWO colors (even/odd
    sources), because rx={W,RAMP} tx={E,RAMP} on one color would loop and misdeliver;
  * streams in different switch positions of one color are time-multiplexed (phases).

This module lowers the IR's communication patterns to streams (dict PE -> route), allocates
streams to (color, position) greedily, and reports colors, positions, phases, conflicts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Tuple, Optional
import math

N, S, E, W, RAMP = "N", "S", "E", "W", "RAMP"
DISTINCT_SOURCE_COLORS = True   # phase fusion (2026-12-02): streams of one source PE in one schedule step get distinct colours (Color.compatible)


def _step_of(name):
    """schedule step encoded in a segment stream name (expand_df.segment_streams: 'seg<step>_...'), else None"""
    if not name or not name.startswith("seg"): return None
    k = 3
    while k < len(name) and name[k].isdigit(): k += 1
    return int(name[3:k]) if k > 3 and k < len(name) and name[k] == "_" else None
COLOR_BUDGET = 24
POSITIONS_PER_COLOR = 4
RING_SWITCH = False      # wse3-hw probe (2026-11-06): the 4 positions form a RING -- the ADV after pos3 returns to pos0.
                         # With the ring a (color, PE) can carry an unbounded sequence of routes as long as it is
                         # 4-periodic: colour time-multiplexing (2026-11-27 design).  set_arch() turns it on for wse3-hw.


def set_arch(arch: str):
    """select the hardware rules: positions per colour and ring switching"""
    global ARCH, POSITIONS_PER_COLOR, RING_SWITCH
    ARCH = arch; r = rules_for(arch)
    POSITIONS_PER_COLOR = r.get("switch_positions", 4); RING_SWITCH = bool(r.get("switch_ring", False))

# Per-architecture hardware semantics learned from the SDK 1.4.0 runs (NOT from documentation
# guesses).  Every route the allocator produces is checked against the target's rules.
ARCH_RULES = {
    "wse2": {"max_rx": 2, "switch_fields_per_position": 1, "reserved_colors": {21, 22, 23}, "usable_uts": range(1, 8)},
    # wse3 under the SDK 1.4.0 SIMULATOR: switch positions compile but SWITCH_ADV control wavelets
    # never advance them (num_switch_pos stays 0) -> single-position schemes only
    "wse3-sim-1.4": {"max_rx": 1, "switch_fields_per_position": 2, "reserved_colors": set(),
                     "usable_uts": range(2, 8), "reserved_queues": {0, 1}, "switch_positions": 1,
                     "routable_colors": 21},
    # real WSE-3, 2026-05 cluster compiler stack (hardware probe 2026-11-06): 4-position ring switches
    # work, 128/128 SWITCH_ADV advanced correctly, cost ~0.5 cycle per advance (noise level);
    # dialect: no `: comptime_struct` on params, no @rpc line, fabric_color on DSDs accepted.
    # The probe reported only 8 user-routable colors on this stack -- to be re-verified.
    # routable colors: the v7 hardware run compiled and executed out_trsm_8x8_multicast with 16 colors (0..15),
    # so the earlier "8 user-routable colors" probe reading was wrong; SpaDA's constants say 0..20 -> 21
    "wse3-hw": {"max_rx": 1, "switch_fields_per_position": 2, "reserved_colors": set(),
                "usable_uts": range(2, 8), "reserved_queues": {0, 1}, "switch_positions": 4,
                "routable_colors": 21, "switch_advance_cycles": 0.5, "switch_ring": True},
    "wse3": None,
}
ARCH = "wse3-sim-1.4"          # or "wse3-hw"; "wse3" is an alias resolved at use


def rules_for(arch: str = None):
    a = arch or ARCH
    if a == "wse3":
        a = "wse3-sim-1.4"
    return ARCH_RULES[a]


def check_route(route: "Route", arch: str = None) -> str:
    """'' if the route is legal on the target, else the reason."""
    rules = rules_for(arch)
    rx, tx = route
    if len(rx) > rules["max_rx"]:
        return f"{len(rx)} rx directions ({sorted(rx)}) > {rules['max_rx']} allowed on {arch or ARCH}"
    return ""

Route = Tuple[FrozenSet[str], FrozenSet[str]]           # (rx, tx)
Stream = Dict[Tuple[int, int], Route]                   # PE (row, col) -> route


def R(rx, tx) -> Route:
    return (frozenset(rx), frozenset(tx))


@dataclass
class Color:
    cid: int
    positions: List[Dict[Tuple[int, int], Route]] = field(default_factory=list)   # position -> PE -> route
    names: List[List[str]] = field(default_factory=list)
    phases: List[set] = field(default_factory=list)                              # position -> phases using it

    def compatible(self, pos: int, stream: Stream, name: str = None) -> bool:
        table = self.positions[pos]
        if not all(table.get(pe, route) == route for pe, route in stream.items()): return False
        step = _step_of(name)
        if DISTINCT_SOURCE_COLORS and step is not None:
            # two streams sourced by the same PE in the same schedule step would share that PE's output queue and run
            # one after the other (a halo round with two fields took four segments instead of one); keep them apart.
            # The step comes from the segment stream name (seg<step>_...); streams of different steps may share.
            mine = {pe for pe, (rx, tx) in stream.items() if RAMP in rx}
            if mine & getattr(self, "_srcs", {}).get((pos, step), set()): return False
        return True

    def add(self, pos: int, stream: Stream, name: str, phase: int):
        self.positions[pos].update(stream)
        self.names[pos].append(name)
        self.phases[pos].add(phase)
        step = _step_of(name)
        if step is not None:
            if not hasattr(self, "_srcs"): self._srcs = {}
            self._srcs.setdefault((pos, step), set()).update(pe for pe, (rx, tx) in stream.items() if RAMP in rx)

    def position_for_phase(self, phase: int) -> Optional[int]:
        for pos, ph in enumerate(self.phases):
            if phase in ph:
                return pos
        return None


@dataclass
class Fabric:
    h: int
    w: int
    colors: List[Color] = field(default_factory=list)
    reserved: int = 2                                   # host memcpy / control

    def _place_one(self, name: str, stream: Stream, pi: int, auto_split: bool, log=None) -> bool:
        """place one stream; `log` (a list) records an undo entry so a bundle can be rolled back."""
        for pe, route in stream.items():
            bad = check_route(route)
            if bad:
                raise ValueError(f"stream {name} at PE {pe}: {bad}")
        def record(kind, cid, pos, keys_added, phase_added):
            if log is not None:
                log.append((kind, cid, pos, keys_added, phase_added))
        for c in self.colors:
            pos = c.position_for_phase(pi)
            if pos is not None:
                if c.compatible(pos, stream, name=name):
                    new_keys = [pe for pe in stream if pe not in c.positions[pos]]
                    c.add(pos, stream, name, pi); record("add", c.cid, pos, new_keys, False); return True
                continue
            for pos in range(len(c.positions)):
                if c.compatible(pos, stream, name=name):
                    new_keys = [pe for pe in stream if pe not in c.positions[pos]]
                    phase_new = pi not in c.phases[pos]
                    c.add(pos, stream, name, pi); record("add", c.cid, pos, new_keys, phase_new); return True
            if len(c.positions) < POSITIONS_PER_COLOR:
                c.positions.append(dict(stream)); c.names.append([name]); c.phases.append({pi})
                record("newpos", c.cid, len(c.positions) - 1, None, True); return True
        if len(self.colors) >= COLOR_BUDGET - self.reserved:
            return False
        c = Color(len(self.colors)); c.positions.append(dict(stream)); c.names.append([name]); c.phases.append({pi})
        self.colors.append(c)
        record("newcolor", c.cid, 0, None, True)
        return True

    def _undo(self, log, pi):
        for kind, cid, pos, keys_added, phase_added in reversed(log):
            c = self.colors[cid]
            if kind == "newcolor":
                self.colors.pop()
            elif kind == "newpos":
                c.positions.pop(); c.names.pop(); c.phases.pop()
            else:
                for pe in keys_added:
                    c.positions[pos].pop(pe, None)
                c.names[pos].pop()
                if phase_added:
                    c.phases[pos].discard(pi)

    # -- allocation ------------------------------------------------------------
    def allocate(self, phases: List[List[Tuple[str, Stream]]], auto_split: bool = True) -> Dict:
        global POSITIONS_PER_COLOR
        POSITIONS_PER_COLOR = min(POSITIONS_PER_COLOR, rules_for().get("switch_positions", POSITIONS_PER_COLOR))
        """phases: a list of phases, each a list of concurrent (name, stream).  Streams of one
        phase must not conflict within a (color, position); later phases may reuse a color in a
        new switch position (time multiplexing) or share a position when compatible.  With
        auto_split, a phase that runs out of colors is split into sequential sub-phases (the
        control-wavelet time multiplexing of HPDC'24); the result reports sub-phases per phase."""
        self._sub = []          # sub-phase counts per original phase
        expanded: List[Tuple[int, List[Tuple[str, Stream]]]] = []
        for pi, phase in enumerate(phases):
            expanded.append((pi, list(phase)))
        sub_count: Dict[int, int] = {}
        pi_eff = 0
        queue = expanded
        while queue:
            orig, phase = queue.pop(0)
            sub_count[orig] = sub_count.get(orig, 0) + 1
            pi = pi_eff; pi_eff += 1
            deferred: List[Tuple[str, Stream]] = []
            for item in phase:
                name, stream = item
                # a BUNDLE (name, [(subname, stream), ...]) is placed atomically: all of its streams
                # in this sub-phase or none (a reduce chain needs all of its links together)
                if isinstance(stream, list):
                    log = []
                    ok_bundle = True
                    for subname, substream in stream:
                        r = self._place_one(subname, substream, pi, auto_split=False, log=log)
                        if not r:
                            ok_bundle = False; break
                    if not ok_bundle:
                        self._undo(log, pi)
                        if auto_split:
                            deferred.append(item); continue
                        return {"ok": False, "why": f"bundle {name} does not fit at phase {pi}", "colors": len(self.colors)}
                    continue
                placed = False
                for c in self.colors:
                    pos = c.position_for_phase(pi)
                    if pos is not None:
                        # this color is already switched to `pos` during phase pi: join only if compatible
                        if c.compatible(pos, stream, name=name):
                            c.add(pos, stream, name, pi); placed = True; break
                        continue
                    # colour not yet used in this phase: reuse a compatible earlier position, or open a new one
                    for pos in range(len(c.positions)):
                        if c.compatible(pos, stream, name=name):
                            c.add(pos, stream, name, pi); placed = True; break
                    if placed:
                        break
                    if len(c.positions) < POSITIONS_PER_COLOR:
                        c.positions.append(dict(stream)); c.names.append([name]); c.phases.append({pi}); placed = True; break
                if not placed:
                    if len(self.colors) >= COLOR_BUDGET - self.reserved:
                        if auto_split:
                            deferred.append((name, stream)); continue
                        return {"ok": False, "why": f"out of colors at phase {pi} ({name})",
                                "colors": len(self.colors)}
                    c = Color(len(self.colors)); c.positions.append(dict(stream)); c.names.append([name]); c.phases.append({pi})
                    self.colors.append(c)
            if deferred:
                if len(deferred) == len(phase):
                    return {"ok": False, "why": "a single stream cannot be placed (positions exhausted)", "colors": len(self.colors)}
                queue.insert(0, (orig, deferred))
        phase_of = {}
        for c in self.colors:
            for p_idx, names in enumerate(c.names):
                for nm in names:
                    phase_of[nm] = min(c.phases[p_idx])
        return {"ok": True, "colors": len(self.colors),
                "positions": sum(len(c.positions) for c in self.colors),
                "max_positions": max((len(c.positions) for c in self.colors), default=0),
                "sub_phases": [sub_count.get(i, 1) for i in range(len(phases))],
                "phase_of": phase_of}


# ----------------------------------------------------------------------------- lowerings
def _line_pes(h, w, axis, index):
    """PEs of row `index` (axis='row') or column `index` (axis='col'), in physical order."""
    if axis == "row":
        return [(index, j) for j in range(w)]
    return [(i, index) for i in range(h)]


def _dirs(axis, forward: bool):
    if axis == "row":
        return (E, W) if forward else (W, E)      # (tx, rx) for a message travelling forward
    return (S, N) if forward else (N, S)


def shift_streams(h, w, axis, placement: List[int], parity_split=True, lines=None) -> List[Tuple[str, Stream]]:
    """every ring position r sends its tile to ring position r+1 (mod n) along each line of the
    axis; placement maps ring position -> physical index.  Each message is a small stream
    (source RAMP->dir, pass-through dir->dir, sink dir->RAMP).  Messages are packed greedily
    into stream classes such that no PE gets two different routes within a class (a sink of
    one message cannot be a pass-through of another on the same color).  Classes are seeded
    by (direction, parity of the source ring position); a conflict opens a new class."""
    n = len(placement)
    lines = list(range(h if axis == "row" else w)) if lines is None else list(lines)
    classes: List[Tuple[str, Stream]] = []
    for r in range(n):
        src, dst = placement[r], placement[(r + 1) % n]
        forward = dst > src
        tx, rx = _dirs(axis, forward)
        step = 1 if forward else -1
        msg: Stream = {}
        for line in lines:
            def pe(p): return (line, p) if axis == "row" else (p, line)
            msg[pe(src)] = R({RAMP}, {tx})
            p = src + step
            while p != dst:
                msg[pe(p)] = R({rx}, {tx})
                p += step
            msg[pe(dst)] = R({rx}, {RAMP})
        base = f"{axis}-{'fwd' if forward else 'bwd'}-{'even' if r % 2 == 0 else 'odd'}"
        if abs(dst - src) > 2:
            base = f"{axis}-wrap"
        placed = False
        for name, st in classes:
            if not name.startswith(base):
                continue
            if all(st.get(pe, route) == route for pe, route in msg.items()):
                st.update(msg); placed = True; break
        if not placed:
            k = sum(1 for name, _ in classes if name.startswith(base))
            classes.append((base + (f"#{k}" if k else ""), dict(msg)))
    return classes


def broadcast_stream(h, w, axis, line, source_index) -> Stream:
    """flooding multicast from one PE along its line to every other PE on it (both ways)."""
    n = w if axis == "row" else h
    st: Stream = {}
    def pe(p): return (line, p) if axis == "row" else (p, line)
    tx_f, rx_f = _dirs(axis, True); tx_b, rx_b = _dirs(axis, False)
    st[pe(source_index)] = R({RAMP}, {tx_f} if source_index < n - 1 else set()) if source_index == 0 else R({RAMP}, {tx_f, tx_b} if 0 < source_index < n - 1 else {tx_b})
    for p in range(source_index + 1, n):
        st[pe(p)] = R({rx_f}, {RAMP, tx_f} if p < n - 1 else {RAMP})
    for p in range(source_index - 1, -1, -1):
        st[pe(p)] = R({rx_b}, {RAMP, tx_b} if p > 0 else {RAMP})
    return st


def chain_streams(h, w, axis, line, members: List[int], backward=False, tag="chain") -> List[Tuple[str, Stream]]:
    """chain along one line through `members` (ascending physical indices; backward=True runs
    from the last member to the first): each member receives from the previous one, sends on;
    PEs between members pass through.  Links are packed into classes with no conflicting routes."""
    def pe(p): return (line, p) if axis == "row" else (p, line)
    tx, rx = _dirs(axis, not backward)
    order = list(members)[::-1] if backward else list(members)
    classes: List[Tuple[str, Stream]] = []
    for k in range(len(order) - 1):
        src, dst = order[k], order[k + 1]
        msg: Stream = {pe(src): R({RAMP}, {tx}), pe(dst): R({rx}, {RAMP})}
        lo, hi = (src + 1, dst) if dst > src else (dst + 1, src)
        for p in range(lo, hi):
            msg[pe(p)] = R({rx}, {tx})
        placed = False
        for name, st in classes:
            if all(st.get(q, route) == route for q, route in msg.items()):
                st.update(msg); placed = True; break
        if not placed:
            classes.append((f"{tag}-{axis}{line}-{'b' if backward else 'f'}{len(classes)}", dict(msg)))
    return classes


# ----------------------------------------------------------------------------- IR points -> fabric programs
def program_circulation(h, w, place_row: List[int], place_col: List[int]) -> Dict:
    """one step of a 2D circulation (Cannon: identity placements; MeshGEMM: interleave)."""
    phase = shift_streams(h, w, "row", place_row) + shift_streams(h, w, "col", place_col)
    f = Fabric(h, w)
    res = f.allocate([phase])
    res["streams"] = [n for n, _ in phase]
    return res


def program_summa(h, w) -> Dict:
    """one step: the owner column broadcasts A's panel along every row, the owner row
    broadcasts B's panel down every column; all steps reuse the same two patterns."""
    phase = []
    for i in range(h):
        phase.append((f"bcastA-row{i}", broadcast_stream(h, w, "row", i, 0)))
    for j in range(w):
        phase.append((f"bcastB-col{j}", broadcast_stream(h, w, "col", j, 0)))
    return Fabric(h, w).allocate([phase])


def program_cross_layer_reduce(h, w, c_r, c_c, layout: str) -> Dict:
    """the cross-layer reduce-scatter of the 3D family: along layer-rows then layer-columns.
    blocked: the c_c partners of in-layer position j_l are at columns j_l, j_l+w_l, ...  -> on
    one physical row there are w_l interleaved chains; interleaved: partners are adjacent."""
    h_l, w_l = h // c_r, w // c_c
    streams_rows, streams_cols = [], []
    if layout == "blocked":
        for i in range(h):
            for jl in range(w_l):
                members = [jl + q * w_l for q in range(c_c)]
                if len(members) > 1:
                    streams_rows += chain_streams(h, w, "row", i, members)
        for j in range(w):
            for il in range(h_l):
                members = [il + q * h_l for q in range(c_r)]
                if len(members) > 1:
                    streams_cols += chain_streams(h, w, "col", j, members)
    else:
        for i in range(h):
            for jl in range(w_l):
                members = [jl * c_c + q for q in range(c_c)]
                if len(members) > 1:
                    streams_rows += chain_streams(h, w, "row", i, members)
        for j in range(w):
            for il in range(h_l):
                members = [il * c_r + q for q in range(c_r)]
                if len(members) > 1:
                    streams_cols += chain_streams(h, w, "col", j, members)
    f = Fabric(h, w)
    res = f.allocate([streams_rows, streams_cols])
    return res


def program_3d(h, w, c_r, c_c, inlayer: str, layout: str, place: str = "interleave") -> Dict:
    """the whole communication of a 3D-family schedule: one in-layer step (all layers at once;
    'local' has none) followed by the cross-layer reduce-scatter (rows, then columns)."""
    import schedule_v4 as S4
    h_l, w_l = h // c_r, w // c_c
    inlayer_phase: List[Tuple[str, Stream]] = []
    if inlayer != "local":
        pr = S4.interleave(w_l) if place == "interleave" else S4.identity(w_l)
        pc = S4.interleave(h_l) if place == "interleave" else S4.identity(h_l)
        if layout == "blocked":
            # every layer is a contiguous sub-grid: build the shift streams on the layer grid and
            # translate them to each layer's physical offset (same colors serve all layers)
            base_r = shift_streams(h_l, w_l, "row", pr); base_c = shift_streams(h_l, w_l, "col", pc)
            for name, st in base_r + base_c:
                full: Stream = {}
                for lr in range(c_r):
                    for lc in range(c_c):
                        for (i, j), route in st.items():
                            full[(i + lr * h_l, j + lc * w_l)] = route
                inlayer_phase.append((name, full))
        else:
            # interleaved: layer (lr, lc) owns physical PEs (i*c_r+lr, j*c_c+lc); a shift of one
            # ring position spans c_c (c_r) physical hops and passes through other layers' PEs
            for lr in range(c_r):
                for lc in range(c_c):
                    place_row = [p * c_c + lc for p in pr]
                    place_col = [p * c_r + lr for p in pc]
                    rows_of_layer = [i for i in range(h) if i % c_r == lr]
                    cols_of_layer = [j for j in range(w) if j % c_c == lc]
                    for name, st in shift_streams(h, w, "row", place_row, lines=rows_of_layer):
                        inlayer_phase.append((f"L{lr},{lc}-{name}", st))
                    for name, st in shift_streams(h, w, "col", place_col, lines=cols_of_layer):
                        inlayer_phase.append((f"L{lr},{lc}-{name}", st))
    cross = program_cross_layer_reduce.__wrapped__(h, w, c_r, c_c, layout) if hasattr(program_cross_layer_reduce, "__wrapped__") else None
    rows, cols = _cross_layer_streams(h, w, c_r, c_c, layout)
    f = Fabric(h, w)
    phases = ([inlayer_phase] if inlayer_phase else []) + [rows, cols]
    res = f.allocate(phases)
    res["inlayer_streams"] = len(inlayer_phase)
    return res


def _cross_layer_streams(h, w, c_r, c_c, layout):
    h_l, w_l = h // c_r, w // c_c
    rows, cols = [], []
    for i in range(h):
        for jl in range(w_l):
            members = [jl + q * w_l for q in range(c_c)] if layout == "blocked" else [jl * c_c + q for q in range(c_c)]
            if len(members) > 1:
                rows += chain_streams(h, w, "row", i, members)
    for j in range(w):
        for il in range(h_l):
            members = [il + q * h_l for q in range(c_r)] if layout == "blocked" else [il * c_r + q for q in range(c_r)]
            if len(members) > 1:
                cols += chain_streams(h, w, "col", j, members)
    return rows, cols


def phases_needed(n_streams_conflicting: int, colors_available: int) -> int:
    """if `n` mutually conflicting streams must run and only `colors_available` colors remain,
    they can be spread over switch positions: capacity = colors * POSITIONS_PER_COLOR per
    sequential sweep."""
    cap = max(1, colors_available * POSITIONS_PER_COLOR)
    return math.ceil(n_streams_conflicting / cap)


if __name__ == "__main__":
    import schedule_v4 as S4
    print("colors as objects: what the known patterns actually need\n")
    for h, w in ((8, 8), (16, 16)):
        can = program_circulation(h, w, S4.identity(w), S4.identity(h))
        mesh = program_circulation(h, w, S4.interleave(w), S4.interleave(h))
        print(f"  {h}x{w}: Cannon (identity)   colors={can['colors']} positions={can['positions']}  streams={can['streams']}")
        print(f"  {h}x{w}: MeshGEMM (interleave) colors={mesh['colors']} positions={mesh['positions']}  streams={mesh['streams']}")
        su = program_summa(h, w)
        print(f"  {h}x{w}: SUMMA one step       colors={su['colors']} positions={su['positions']}")
    print("\n  3D cross-layer reduce-scatter (chains between layer partners):")
    for (h, w, c_r, c_c) in ((16, 16, 2, 2), (32, 32, 4, 4), (32, 32, 4, 8), (64, 64, 8, 8)):
        for layout in ("interleaved", "blocked"):
            r = program_cross_layer_reduce(h, w, c_r, c_c, layout)
            if r["ok"]:
                print(f"     {h}x{w} c={c_r*c_c} ({c_r}x{c_c}) {layout:11s}: colors={r['colors']:2d} positions={r['positions']:3d} max_pos/color={r['max_positions']}")
            else:
                print(f"     {h}x{w} c={c_r*c_c} ({c_r}x{c_c}) {layout:11s}: {r['why']}")
    print("\n  (blocked cross-layer chains: w_l interleaved chains per physical row, 2 colors each;")
    print("   with 4 switch positions per color the allocator time-multiplexes before running out)")


# ----------------------------------------------------------------------------- analytic packing (for large grids)
_INLAYER_CACHE: Dict = {}


def inlayer_colors(c_r, c_c, inlayer, layout, place="interleave") -> int:
    """colors of the in-layer step, measured by the allocator on a small proxy grid with the
    same (c_r, c_c) (the count depends on the layer tiling, not on the layer size)."""
    if inlayer == "local":
        return 0
    key = (c_r, c_c, layout, place)
    if key not in _INLAYER_CACHE:
        h = max(8, 4 * c_r); w = max(8, 4 * c_c)
        import schedule_v4 as S4
        h_l, w_l = h // c_r, w // c_c
        pr = S4.interleave(w_l) if place == "interleave" else S4.identity(w_l)
        pc = S4.interleave(h_l) if place == "interleave" else S4.identity(h_l)
        phase = []
        if layout == "blocked":
            base = shift_streams(h_l, w_l, "row", pr) + shift_streams(h_l, w_l, "col", pc)
            for name, st in base:
                full = {}
                for lr in range(c_r):
                    for lc in range(c_c):
                        for (i, j), route in st.items():
                            full[(i + lr * h_l, j + lc * w_l)] = route
                phase.append((name, full))
        else:
            for lr in range(c_r):
                for lc in range(c_c):
                    place_row = [p * c_c + lc for p in pr]; place_col = [p * c_r + lr for p in pc]
                    phase += shift_streams(h, w, "row", place_row, lines=[i for i in range(h) if i % c_r == lr])
                    phase += shift_streams(h, w, "col", place_col, lines=[j for j in range(w) if j % c_c == lc])
        res = Fabric(h, w).allocate([phase], auto_split=False)
        _INLAYER_CACHE[key] = res["colors"] if res["ok"] else 10 ** 6
    return _INLAYER_CACHE[key]


def colors_and_phases(h, w, c_r, c_c, inlayer, layout, place="interleave") -> Dict:
    """colors used and sub-phases (in-layer, cross-rows, cross-cols) for a 3D-family schedule:
    in-layer colors from the allocator proxy; cross-layer chains packed analytically:
    blocked -> 2*w_l (2*h_l) mutually conflicting chain streams per phase, interleaved -> 2;
    capacity per sweep = free colors x POSITIONS_PER_COLOR."""
    budget = COLOR_BUDGET - 2
    c = c_r * c_c
    inl = inlayer_colors(c_r, c_c, inlayer, layout, place)
    if inl > budget:
        return {"ok": False, "why": "in-layer shifts exceed the color budget", "colors": inl}
    h_l, w_l = h // c_r, w // c_c
    free = budget - inl
    cap = max(1, free * POSITIONS_PER_COLOR)
    rows_streams = (2 * w_l if layout == "blocked" else 2) if c_c > 1 else 0
    cols_streams = (2 * h_l if layout == "blocked" else 2) if c_r > 1 else 0
    ph_rows = math.ceil(rows_streams / cap) if rows_streams else 0
    ph_cols = math.ceil(cols_streams / cap) if cols_streams else 0
    colors = inl + min(free, max(rows_streams, cols_streams))
    return {"ok": True, "colors": colors, "inlayer_colors": inl, "phases": (1, max(1, ph_rows), max(1, ph_cols))}


def cross_layer_sweeps(n: int, c: int, layout: str, free_colors: int) -> int:
    """sub-phases needed for the cross-layer chains along one line of n PEs tiled into c layers
    (one representative line: chains on other lines are copies on disjoint PEs and share
    colors), allocated with the allocator under `free_colors`."""
    if c <= 1 or free_colors <= 0:
        return 1 if c > 1 else 0
    n_l = n // c
    streams = []
    for jl in range(n_l):
        members = [jl + q * n_l for q in range(c)] if layout == "blocked" else [jl * c + q for q in range(c)]
        streams += chain_streams(1, n, "row", 0, members)
    f = Fabric(1, n, reserved=COLOR_BUDGET - free_colors)
    res = f.allocate([streams])
    return res["sub_phases"][0] if res["ok"] else 10 ** 6


def colors_and_phases(h, w, c_r, c_c, inlayer, layout, place="interleave") -> Dict:
    budget = COLOR_BUDGET - 2
    inl = inlayer_colors(c_r, c_c, inlayer, layout, place)
    if inl > budget:
        return {"ok": False, "why": "in-layer shifts exceed the color budget", "colors": inl}
    free = budget - inl
    ph_rows = cross_layer_sweeps(w, c_c, layout, free)
    ph_cols = cross_layer_sweeps(h, c_r, layout, free)
    if ph_rows >= 10 ** 6 or ph_cols >= 10 ** 6:
        return {"ok": False, "why": "cross-layer chains cannot be placed", "colors": budget}
    colors = inl + (min(free, 2 * max(w // c_c if c_c > 1 else 0, h // c_r if c_r > 1 else 0)) if layout == "blocked" else (2 if c_r * c_c > 1 else 0))
    return {"ok": True, "colors": colors, "inlayer_colors": inl, "phases": (1, max(1, ph_rows), max(1, ph_cols))}


# =============================================================================================
# Switch-based allocation (WSE-3 hardware semantics, validated on the real machine 2026-11-06):
# a color holds up to 4 positions per PE, each position = (ONE rx direction, tx set).  Positions
# advance when a SWITCH_ADV control wavelet passes the router; the sender emits it after the last
# data of a phase ("close"), so exactly the PEs on that stream's path (source included) advance.
# Allocation is greedy per color with the first-lap rule: a PE's current position index equals the
# number of closes it has been on; a stream can use a color on a PE if the PE's current position
# already has the needed route, or if the PE is at the end of its position list and the new route
# can be appended as the next position.  No ring wrap-around is used (<= 4 positions per PE).
# =============================================================================================
# Switch protocol (as in Cerebras csl-examples/benchmarks/cholesky, validated on hardware): the SOURCE of a
# stream sends the SWITCH_ADV control wavelet as its last act on the color, in-band behind its data, so every
# router on the path flips only after the data has passed; the next source on that color must be a downstream
# receiver of that stream (it has seen the ADV go by).  SwitchColor.can_place enforces exactly this
# (_advance_observed); the emitter issues CTRL after the WAIT that completes the sends.  Positions may be
# single-field on wse2 (.pos1 = .{ .tx = EAST }) and the official code uses pop_mode.pop_on_advance.
class SwitchColor:
    def __init__(self, cid):
        self.cid = cid
        self.positions: Dict[Tuple[int, int], List[Route]] = {}
        self.advances: Dict[Tuple[int, int], int] = {}
        self.uses: List[Tuple[int, str]] = []             # (phase, stream name)
        self.last_stream: Dict[Tuple[int, int], Stream] = {}   # PE -> the last stream that used this color on it

    @staticmethod
    def _source(stream: Stream):
        for pe, (rx, tx) in stream.items():
            if RAMP in rx:
                return pe
        return None

    def can_place(self, stream: Stream) -> bool:
        """Position-advance ordering is only guaranteed by the fabric IN-BAND: a router's position changes when
        the previous stream's SWITCH_ADV passes it.  A new stream may therefore reuse the color on a router
        only if its source provably comes after that advance: the source must have been a participant of the
        router's previous stream (it received, or sent, that stream's data on the same line), so its send
        trails the ADV.  Otherwise the new data can race the ADV (seen in the switch-aware executor)."""
        src = self._source(stream)
        for pe, route in stream.items():
            if len(route[0]) != 1:
                return False
            pos = self.positions.get(pe, []); adv = self.advances.get(pe, 0)
            if not pos:
                continue
            prev = self.last_stream.get(pe)
            if prev is not None and not self._advance_observed(prev, pe, src, stream):
                return False
            slot = adv % POSITIONS_PER_COLOR if RING_SWITCH else adv      # ring: the k-th ADV lands on position k mod 4
            if slot < len(pos):
                if pos[slot] != route:
                    return False
            else:                                          # slot == len(pos): needs a new position
                if len(pos) >= POSITIONS_PER_COLOR:
                    return False
        return True

    @staticmethod
    def _advance_observed(prev: Stream, router, src, new: Stream = None) -> bool:
        """is the new source `src` guaranteed to send AFTER prev's SWITCH_ADV passed `router`?
        The ADV travels in-band behind prev's data from prev's source outward.  Safe cases:
          (a) router == src (src received data and ADV);
          (b) router lies on prev's path between prev's source and src: the ADV passed it before src;
          (c) the new stream travels in the SAME direction as prev and router is downstream of src on
              prev's path: the new data trails the ADV on the same links.
        src must itself be a destination of prev (a relay never knows when the data has passed)."""
        psrc = SwitchColor._source(prev)
        if src not in prev or psrc is None:
            return False
        if RAMP not in prev[src][1]:
            return False
        if router == src:
            return True
        def axis_of(a, b): return "row" if a[0] == b[0] else ("col" if a[1] == b[1] else None)
        ax = axis_of(psrc, src)
        if ax is None or axis_of(src, router) != ax:
            return False
        idx = (lambda p: p[1]) if ax == "row" else (lambda p: p[0])
        a, b, r = idx(psrc), idx(src), idx(router)
        if min(a, b) <= r <= max(a, b):
            return True                                                     # (b)
        if new is not None:
            prev_dir = 1 if b > a else -1
            new_tx = new[src][1]
            fwd = {"row": (E, W), "col": (S, N)}[ax]
            new_dir = 1 if fwd[0] in new_tx else (-1 if fwd[1] in new_tx else 0)
            if new_dir == prev_dir and (r - b) * prev_dir > 0:
                return True                                                 # (c)
        return False

    def place(self, stream: Stream, phase: int, name: str):
        for pe, route in stream.items():
            pos = self.positions.setdefault(pe, []); adv = self.advances.get(pe, 0)
            slot = adv % POSITIONS_PER_COLOR if RING_SWITCH else adv
            if slot >= len(pos):
                pos.append(route)
            self.last_stream[pe] = stream
        self.uses.append((phase, name))

    def close(self, stream: Stream):
        for pe in stream:
            self.advances[pe] = self.advances.get(pe, 0) + 1


class SwitchFabric:
    def __init__(self, h, w, budget=None):
        self.h, self.w = h, w
        self.budget = budget or rules_for().get("routable_colors", COLOR_BUDGET - 2)
        self.colors: List[SwitchColor] = []
        self.color_of: Dict[str, int] = {}
        self.position_at: Dict[int, Dict[Tuple[int, int], Dict[int, int]]] = {}   # phase -> pe -> cid -> position index

    def allocate(self, phases: List[List[Tuple[str, Stream]]]) -> Dict:
        for pi, phase in enumerate(phases):
            placed_here: List[Tuple[SwitchColor, Stream]] = []
            for name, stream in phase:
                # streams of one phase on one color must not overlap on any PE
                busy = {}
                for c, st in placed_here:
                    for pe in st:
                        busy.setdefault(c.cid, set()).add(pe)
                target = None
                for c in self.colors:
                    if any(pe in busy.get(c.cid, set()) for pe in stream):
                        continue
                    if c.can_place(stream):
                        target = c; break
                if target is None:
                    if len(self.colors) >= self.budget:
                        return {"ok": False, "why": f"out of colors at phase {pi} ({name})", "colors": len(self.colors)}
                    target = SwitchColor(len(self.colors)); self.colors.append(target)
                target.place(stream, pi, name); self.color_of[name] = target.cid
                placed_here.append((target, stream))
            # record the position every PE is in during this phase, then close all streams
            snap = {}
            for c in self.colors:
                for pe, pos in c.positions.items():
                    adv = c.advances.get(pe, 0)
                    if adv < len(pos) or RING_SWITCH:
                        snap.setdefault(pe, {})[c.cid] = adv
            self.position_at[pi] = snap
            for c, st in placed_here:
                c.close(st)
        return {"ok": True, "colors": len(self.colors),
                "max_positions": max((len(p) for c in self.colors for p in c.positions.values()), default=0)}

    def route_table(self, phase: int):
        tbl = {}
        for c in self.colors:
            for pe, pos in c.positions.items():
                idx = self.position_at.get(phase, {}).get(pe, {}).get(c.cid)
                if idx is not None:
                    tbl[(pe, c.cid)] = pos[idx % len(pos)] if RING_SWITCH else pos[idx]
        return tbl


# =============================================================================================
# Switch protocol learned from Cerebras csl-examples/benchmarks/cholesky (2026-11-09):
#   * the PE that has just sent its LAST data on a color emits the SWITCH_ADV itself, so the
#     position change travels in-band behind the data (no race by construction);
#   * positions are only consumed when a role actually changes ("close elision");
#   * the new sender must be a downstream receiver of the old stream on the same line.
# SwitchFabric2 = SwitchFabric + close elision + per-stream "needs ADV" flags for the emitter.
# =============================================================================================
class SwitchFabric2(SwitchFabric):
    def allocate(self, phases):
        res = super().allocate(phases)
        if not res["ok"]:
            return res
        # pass 2: per (color, PE) the sequence of (phase, route) uses; a stream's close is needed only if
        # some PE on its path has a DIFFERENT route at its next use on that color.  Positions are then the
        # routes at the close events a PE actually experiences (duplicates where an ADV passes a router
        # whose role does not change).
        self.needs_adv = {}                                   # stream name -> bool
        for c in self.colors:
            uses_by_pe = {}
            name_by_phase = {}
            for (phase, name) in c.uses:
                name_by_phase.setdefault(phase, []).append(name)
            # recover each stream's PE set and routes from the allocation record
            streams = self._streams_by_name
            for (phase, name) in c.uses:
                for pe, route in streams[name].items():
                    uses_by_pe.setdefault(pe, []).append((phase, name, route))
            for (phase, name) in c.uses:
                need = False
                for pe, route in streams[name].items():
                    seq = uses_by_pe[pe]
                    k = next(i for i, u in enumerate(seq) if u[1] == name)
                    if k + 1 < len(seq) and seq[k + 1][2] != route:
                        need = True; break
                self.needs_adv[name] = need
            # recompute positions with elision: walk each PE's uses; a new position is appended only when
            # the route differs from the current one AND the previous stream on this PE emitted an ADV
            newpos = {}
            for pe, seq in uses_by_pe.items():
                pos = []
                for i, (phase, name, route) in enumerate(seq):
                    if not pos:
                        pos.append(route); continue
                    prev_name = seq[i - 1][1]
                    if self.needs_adv[prev_name]:
                        pos.append(route)          # ADV passed this router: a new (possibly duplicate) position
                newpos[pe] = pos
            c.positions = newpos
        self.max_positions_after_elision = max((len(p) for c in self.colors for p in c.positions.values()), default=0)
        res["max_positions"] = self.max_positions_after_elision
        res["adv_streams"] = sum(1 for v in self.needs_adv.values() if v)
        res["ok"] = self.max_positions_after_elision <= POSITIONS_PER_COLOR
        if not res["ok"]:
            res["why"] = f"{self.max_positions_after_elision} positions needed after elision"
        return res

    def allocate_streams(self, phases):
        self._streams_by_name = {name: st for phase in phases for name, st in phase}
        return self.allocate(phases)
