"""Dataflow schedules -> per-PE programs, WSE-3 RELAY lowering.

WSE-3 routes take at most ONE rx direction, which kills both the switch-based (v1) and the
flood (v2) multicast schemes.  Lowering used here: a line multicast becomes a SOFTWARE
STORE-AND-FORWARD chain.  Per direction d there are two colors keyed by the parity of the
physical index: on color (d, 0) even PEs are senders (rx RAMP -> tx d) and odd PEs receivers
(rx opp(d) -> tx RAMP); on (d, 1) the roles swap.  A PE receives a block on one color and
re-sends it on the other, so every route has a single rx direction, every PE uses at most
4 receive + 4 send colors (8 colors total, independent of grid size), and no switch position
is needed.  A broadcast of distance k takes k sub-steps (hop pipeline); all broadcasts of one DF
step run concurrently and the sub-steps are merged by hop index.
Cost implication (must be reflected in the model): a line multicast of B words to distance k
now costs k * (B * link + STAGE) instead of B + k (hardware flooding)."""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import sys
sys.path.insert(0, _ROOT)
import fabric as F
import dataflow as DF
from expand import PEStep

PE = Tuple[int, int]
OPP = {"E": "W", "W": "E", "S": "N", "N": "S"}
DIRNAME = {"E": "EAST", "W": "WEST", "S": "SOUTH", "N": "NORTH"}


def relay_streams(h: int, w: int) -> List[Tuple[str, F.Stream]]:
    out = []
    for d in ("E", "W", "S", "N"):
        for parity in (0, 1):
            st: F.Stream = {}
            for y in range(h):
                for x in range(w):
                    idx = x if d in ("E", "W") else y
                    n = w if d in ("E", "W") else h
                    has_next = (idx < n - 1) if d in ("E", "S") else (idx > 0)
                    has_prev = (idx > 0) if d in ("E", "S") else (idx < n - 1)
                    if idx % 2 == parity:
                        if has_next: st[(y, x)] = F.R({F.RAMP}, {d})          # sender role
                    else:
                        if has_prev: st[(y, x)] = F.R({OPP[d]}, {F.RAMP})     # receiver role
            out.append((f"{d}{parity}", st))
    return out


def send_color(d: str, idx: int) -> str:
    return f"{d}{idx % 2}"


def recv_color(d: str, idx: int) -> str:
    return f"{d}{(idx + 1) % 2}"


@dataclass
class ExpandedDF:
    sched: DF.DFSchedule
    steps: List[List[Dict[PE, PEStep]]]      # per DF step: list of sub-steps (hop pipeline), each per-PE
    streams: List[Tuple[str, F.Stream]]


def expand_dataflow(S: DF.DFSchedule) -> ExpandedDF:
    assert not DF.LITE
    h, w = S.h, S.w
    words = S.b * S.b
    steps = []
    for si, st in enumerate(S.steps):
        subs: List[Dict[PE, PEStep]] = []
        def sub(k):
            while len(subs) <= k:
                subs.append({})
            return subs[k]
        for blk, src, axis, dests in sorted(st.comms, key=lambda c: (c[2], c[1], c[0])):
            bname = "_".join(map(str, blk)); words = S.words_of(blk)
            line = src[0] if axis == "row" else src[1]
            idx = src[1] if axis == "row" else src[0]
            n = w if axis == "row" else h
            def pe_at(p): return (line, p) if axis == "row" else (p, line)
            dest_idx = {(d[1] if axis == "row" else d[0]) for d in dests}
            for d, step_dir in ((("E", +1), ("W", -1)) if axis == "row" else (("S", +1), ("N", -1))):
                reach = [p for p in dest_idx if (p > idx) == (step_dir > 0)]
                if not reach:
                    continue
                far = max(reach) if step_dir > 0 else min(reach)
                # hop k: PE at idx + k*step_dir receives (k>=1); the PE at idx + (k-1)*step_dir sends
                p = idx; k = 0
                while p != far:
                    nxt = p + step_dir
                    sub(k).setdefault(pe_at(p), PEStep()).sends.append((send_color(d, p), DIRNAME[d], words, bname))
                    sub(k).setdefault(pe_at(nxt), PEStep()).recvs.append((recv_color(d, nxt), words, bname))
                    p = nxt; k += 1
        comp: Dict[PE, PEStep] = {}
        for pe, ops in st.ops.items():
            for name, flops, ins, outs in ops:
                comp.setdefault(pe, PEStep()).compute.append((name, {"flops": flops, "in": ["_".join(map(str, b)) for b in ins], "out": ["_".join(map(str, b)) for b in outs]}))
        if comp:
            subs.append(comp)                      # computes after all hops of this DF step
        steps.append(subs)
    return ExpandedDF(S, steps, relay_streams(h, w))


def validate(ex: ExpandedDF, verbose=True):
    """route legality on the target + sub-step simulation: each receiver gets exactly what it
    expects, in order, and every hop's sender holds the block (received in an earlier sub-step
    or at home)."""
    import fabsim
    S = ex.sched; h, w = S.h, S.w
    f = F.Fabric(h, w)
    res = f.allocate([ex.streams], auto_split=False)
    assert res["ok"], res
    color_of = {nm: c.cid for c in f.colors for names in c.names for nm in names}
    tbl = fabsim.route_table(f)
    held = {}
    for blk in S.initial:
        held.setdefault(S.home(blk), set()).add("_".join(map(str, blk)))
    problems = []
    early = {}                      # payloads delivered by streaming forwards before the sub-step that expects them
    for si, subs in enumerate(ex.steps):
        for ki, sub in enumerate(subs):
            expected, got = {}, {pe: list(v) for pe, v in early.items()}; early = {}
            for pe, pst in sub.items():
                sends = list(pst.sends) + [(oname, direction, words, ybuf) for name, oname, direction, words, ybuf in getattr(pst, "addfwds", [])]
                for name, direction, words, buf in sends:
                    if buf not in held.get(pe, set()) and not _holds_view(held, pe, buf):
                        problems.append(f"step {si} hop {ki}: {pe} relays {buf} it does not hold"); continue
                    try:
                        # a send goes out on every tx direction of the source's route (the hardware fans out)
                        rx_, tx_ = tbl[(pe, color_of[name])]
                        dl = {}
                        for d_ in tx_:
                            if d_ == "RAMP": continue
                            for dd, pl in fabsim.inject(tbl, h, w, pe, color_of[name], d_, (name, pe, buf)).items(): dl.setdefault(dd, []).extend(pl)
                    except RuntimeError as e:
                        problems.append(f"step {si} hop {ki}: {e}"); continue
                    for d, pl in dl.items(): got.setdefault(d, []).extend(pl)
                for name, words, buf in pst.recvs:
                    expected.setdefault(pe, []).append((name, buf))
                for name, words, ybuf in list(getattr(pst, "recvadds", [])) + list(getattr(pst, "recvstreams", [])):
                    expected.setdefault(pe, []).append((name, None))
                for name, oname, direction, words, ybuf in getattr(pst, "addfwds", []):
                    expected.setdefault(pe, []).append((name, None))
                for name, args in pst.compute:
                    for o in args["out"]: held.setdefault(pe, set()).add(o)
            for pe in set(expected) | set(got):
                e = sorted(expected.get(pe, [])); gl = got.get(pe, [])
                # match by stream name (a fused receive has no buffer); unmatched payloads carry over to later sub-steps
                rest = list(gl)
                for name, buf in e:
                    m = next((p for p in rest if p[0] == name and (buf is None or p[2] == buf)), None)
                    if m is None: problems.append(f"step {si} hop {ki}: PE {pe} expected {(name, buf)} got {[(p[0], p[2]) for p in gl][:3]}")
                    else: rest.remove(m)
                    if buf is not None: held.setdefault(pe, set()).add(buf)
                if rest: early[pe] = rest
            if len(problems) > 5: break
    for pe, rest in early.items():
        problems.append(f"undelivered payloads at {pe}: {[(p[0], p[2]) for p in rest][:3]}")
    if verbose:
        hops = sum(len(subs) for subs in ex.steps)
        print(f"  {S.name}: {len(S.steps)} DF steps, {hops} sub-steps, colors={res['colors']} (relay scheme, single-rx routes) -> {'OK' if not problems else problems[:3]}")
    return not problems, res, color_of


# ============================================================================================
# Per-source MULTICAST lowering (official WSE-3 idioms: single-rx routes + runtime input-queue
# rebinding, SDK tutorial topic 16).  One color per source column (row broadcasts) and one per
# source row (column broadcasts): at the source rx RAMP -> tx {E, W}; east of it rx W -> tx {E, RAMP}
# (last PE: tx {RAMP}); west of it rx E -> tx {W, RAMP}.  Every route has ONE rx direction, the
# hardware floods the line (cost B + distance), and a PE sends on exactly two colors (its own
# column's and its own row's) -> two fixed output queues.  Receives: the colors a PE listens on
# change from step to step, so the program REBINDs its input queues (after the previous receive
# on that queue completed, i.e. after a WAIT).  Needs h + w colors: usable for h + w <= 22.
# ============================================================================================
def multicast_streams(h: int, w: int) -> List[Tuple[str, F.Stream]]:
    out = []
    for j in range(w):                                   # row broadcasts from source column j
        st: F.Stream = {}
        for y in range(h):
            for x in range(w):
                if x == j:
                    tx = set()
                    if j < w - 1: tx.add(F.E)
                    if j > 0: tx.add(F.W)
                    st[(y, x)] = F.R({F.RAMP}, tx)
                elif x > j:
                    st[(y, x)] = F.R({F.W}, {F.E, F.RAMP} if x < w - 1 else {F.RAMP})
                else:
                    st[(y, x)] = F.R({F.E}, {F.W, F.RAMP} if x > 0 else {F.RAMP})
        out.append((f"row-src{j}", st))
    for i in range(h):                                   # column broadcasts from source row i
        st = {}
        for y in range(h):
            for x in range(w):
                if y == i:
                    tx = set()
                    if i < h - 1: tx.add(F.S)
                    if i > 0: tx.add(F.N)
                    st[(y, x)] = F.R({F.RAMP}, tx)
                elif y > i:
                    st[(y, x)] = F.R({F.N}, {F.S, F.RAMP} if y < h - 1 else {F.RAMP})
                else:
                    st[(y, x)] = F.R({F.S}, {F.N, F.RAMP} if y > 0 else {F.RAMP})
        out.append((f"col-src{i}", st))
    return out


MAX_RECV_COLORS = 6      # input queues 2..7 on wse3
MAX_ASYNC_OPS = 6        # microthreads 2..7: at most 6 concurrent async ops per PE

def _split_by_queue_budget(comms, h, w):
    """greedy: partition a step's comms into groups where every PE (a) receives on <= MAX_RECV_COLORS distinct
    per-source colors (hardware flooding: every PE on the line receives) and (b) has <= MAX_ASYNC_OPS async ops
    (sends + receives) in the group.  (b) guarantees every PE posts ALL its ops of a group before its WAIT, so
    no PE can wait on a send that another PE only posts after its own WAIT (the circular wait that deadlocked
    the 2.5D multicast carrier in the executor)."""
    groups = []
    for cm in sorted(comms, key=lambda c: (c[2], c[1], c[0])):
        blk, src, axis, dests = cm
        name = f"row-src{src[1]}" if axis == "row" else f"col-src{src[0]}"
        line = [(src[0], x) for x in range(w)] if axis == "row" else [(y, src[1]) for y in range(h)]
        placed = False
        for g in groups:
            recv, send, ops = g["recv"], g["send"], g["ops"]
            ok = (all(len(recv.get(pe, set()) | {name}) <= MAX_RECV_COLORS for pe in line if pe != src)
                  and len(send.get(src, set()) | {name}) <= MAX_RECV_COLORS
                  and all(ops.get(pe, 0) + 1 <= MAX_ASYNC_OPS for pe in line))
            if ok:
                g["comms"].append(cm)
                for pe in line:
                    ops[pe] = ops.get(pe, 0) + 1
                    if pe != src: recv.setdefault(pe, set()).add(name)
                send.setdefault(src, set()).add(name); placed = True; break
        if not placed:
            groups.append({"comms": [cm], "recv": {pe: {name} for pe in line if pe != src}, "send": {src: {name}}, "ops": {pe: 1 for pe in line}})
    return [g["comms"] for g in groups]


def expand_dataflow_multicast(S: DF.DFSchedule) -> ExpandedDF:
    assert not DF.LITE
    h, w = S.h, S.w
    assert h + w <= 22, "per-source multicast needs h + w colors (<= 22); use the relay lowering"
    words = S.b * S.b
    steps = []
    for si, st in enumerate(S.steps):
      groups = _split_by_queue_budget(st.comms, h, w) or [[]]
      for gi, comms in enumerate(groups):
        sub: Dict[PE, PEStep] = {}
        for blk, src, axis, dests in comms:
            bname = "_".join(map(str, blk)); words = S.words_of(blk)
            name = f"row-src{src[1]}" if axis == "row" else f"col-src{src[0]}"
            sp = sub.setdefault(src, PEStep())
            sp.sends.append((name, "BOTH", words, bname))
            # hardware flooding delivers to EVERY PE on the line in both directions: destinations keep the block,
            # the others must still drain it (into the scratch slot) or the router stalls on an unbound queue
            dset = set(dests)
            line_pes = [(src[0], x) for x in range(w)] if axis == "row" else [(y, src[1]) for y in range(h)]
            for d in line_pes:
                if d == src: continue
                sub.setdefault(d, PEStep()).recvs.append((name, words, bname if d in dset else "_scratch"))
        comp: Dict[PE, PEStep] = {}
        if gi == len(groups) - 1:
            for pe, ops in st.ops.items():
                for name, flops, ins, outs in ops:
                    comp.setdefault(pe, PEStep()).compute.append((name, {"flops": flops, "in": ["_".join(map(str, b)) for b in ins], "out": ["_".join(map(str, b)) for b in outs]}))
        subs = ([sub] if sub else []) + ([comp] if comp else [])
        if subs: steps.append(subs)
    ex = ExpandedDF(S, steps, multicast_streams(h, w))
    ex.mode = "multicast"
    return ex


def pst_recvs_of(sub, pe):
    pst = sub.get(pe); return list(pst.recvs) if pst is not None else []


def validate_multicast(ex: ExpandedDF, verbose=True):
    import fabsim
    S = ex.sched; h, w = S.h, S.w
    f = F.Fabric(h, w)
    res = f.allocate([ex.streams], auto_split=False)
    assert res["ok"], res
    color_of = {nm: c.cid for c in f.colors for names in c.names for nm in names}
    tbl = fabsim.route_table(f)
    problems = []
    for si, subs in enumerate(ex.steps):
        for sub in subs:
            expected, got = {}, {}
            for pe, pst in sub.items():
                for name, direction, words, buf in pst.sends:
                    rx, tx = tbl[(pe, color_of[name])]
                    for d in tx:
                        if d == "RAMP": continue
                        try:
                            dl = fabsim.inject(tbl, h, w, pe, color_of[name], d, (name, pe, buf))
                        except RuntimeError as e:
                            problems.append(f"step {si}: {e}"); continue
                        for dd, pl in dl.items(): got.setdefault(dd, []).extend(pl)
                for name, words, buf in pst.recvs:
                    expected.setdefault(pe, []).append((name, buf))
            for pe in set(expected) | set(got):
                e = sorted((n, b) for n, b in expected.get(pe, []) if b != "_scratch"); g = sorted((p[0], p[2]) for p in got.get(pe, []))
                missing = [t for t in e if t not in g]; n_scratch = sum(1 for n, b in expected.get(pe, []) if b == "_scratch")
                if missing or len(g) - len(e) != n_scratch:
                    problems.append(f"step {si}: PE {pe} missing {missing[:2]} extra {len(g) - len(e)} scratch {n_scratch}")
                # ORDER (2026-11-26): a colour is one FIFO per receiving PE.  Two sources injecting on the same colour
                # towards one PE in a sub-step make the arrival order undefined; with one source, the payloads arrive
                # in the sender's program order and the receives posted on that colour must be in the same order.
                by_color: Dict = {}
                for name, src, buf in got.get(pe, []): by_color.setdefault(color_of[name], []).append((src, buf))
                for cid, lst in by_color.items():
                    srcs = {src for src, _ in lst}
                    if len(srcs) > 1:
                        problems.append(f"step {si}: PE {pe} receives colour {cid} from {len(srcs)} sources in one sub-step (order undefined): {sorted(srcs)[:3]}"); continue
                    arrive = [buf for _, buf in lst]
                    posted = [buf for name, words, buf in pst_recvs_of(sub, pe) if color_of[name] == cid]
                    for a_, p_ in zip(arrive, posted):
                        if p_ != "_scratch" and a_ != p_:
                            problems.append(f"step {si}: PE {pe} colour {cid}: payloads arrive as {arrive[:4]} but receives are posted as {posted[:4]}"); break
            if len(problems) > 5: break
    if verbose:
        print(f"  {S.name}: {len(S.steps)} DF steps, colors={res['colors']} (per-source multicast, single-rx, queue rebinding) -> {'OK' if not problems else problems[:3]}")
    return not problems, res, color_of


# ============================================================================================
# SWITCHED MULTICAST lowering (real WSE-3): each DF step's multicasts are directional line streams
# (source rx RAMP -> tx d; relays rx opp(d) -> tx {d, RAMP}; last rx opp(d) -> tx {RAMP}); colors are
# reused across steps through switch positions (fabric.SwitchFabric); the source emits a
# SWITCH_ADV ("close") after its last block on the stream in that step.
# ============================================================================================
def _line_stream(h, w, axis, line, idx, far, d, dest_set=None):
    """directional line stream; PEs between source and the farthest destination relay, and only the
    PEs in dest_set (default: all) also deliver to RAMP"""
    st: F.Stream = {}
    step = 1 if d in ("E", "S") else -1
    def pe(p): return (line, p) if axis == "row" else (p, line)
    opp = {"E": F.W, "W": F.E, "S": F.N, "N": F.S}[d]
    st[pe(idx)] = F.R({F.RAMP}, {d})
    p = idx + step
    while p != far:
        st[pe(p)] = F.R({opp}, {d, F.RAMP} if (dest_set is None or p in dest_set) else {d}); p += step
    st[pe(far)] = F.R({opp}, {F.RAMP})
    return st


def expand_dataflow_switched(S: DF.DFSchedule):
    assert not DF.LITE
    h, w = S.h, S.w
    words = S.b * S.b
    steps, phases = [], []
    for si, st in enumerate(S.steps):
        sub: Dict[PE, PEStep] = {}
        # one stream per (source PE, direction) per step; its destination set is the UNION over all the
        # blocks that source sends that way in this step (several blocks of one source share a stream, FIFO)
        reach_of: Dict[str, set] = {}
        meta: Dict[str, tuple] = {}
        items = []
        for blk, src, axis, dests in sorted(st.comms, key=lambda c: (c[2], c[1], c[0])):
            bname = "_".join(map(str, blk))
            line = src[0] if axis == "row" else src[1]
            idx = src[1] if axis == "row" else src[0]
            dest_idx = {(d[1] if axis == "row" else d[0]) for d in dests}
            for d, pos in ((("E", +1), ("W", -1)) if axis == "row" else (("S", +1), ("N", -1))):
                reach = {p for p in dest_idx if (p > idx) == (pos > 0)}
                if not reach:
                    continue
                name = f"s{si}-{axis}{line}-{d}-from{idx}"
                reach_of.setdefault(name, set()).update(reach); meta[name] = (axis, line, idx, d, pos)
                items.append((name, src, bname, reach, axis, line, d))
        phase = []
        for name, (axis, line, idx, d, pos) in meta.items():
            reach = reach_of[name]; far = max(reach) if pos > 0 else min(reach)
            phase.append((name, _line_stream(h, w, axis, line, idx, far, d, reach)))
        # hardware flooding delivers EVERY block on a stream to every RAMP-enabled PE of the stream: a PE in
        # the union destination set receives all blocks of that stream in order and drops the ones it does
        # not need into a scratch slot
        for name, src, bname, reach, axis, line, d in items:
            sub.setdefault(src, PEStep()).sends.append((name, DIRNAME[d], words, bname))
            for p in sorted(reach_of[name]):
                dest = (line, p) if axis == "row" else (p, line)
                sub.setdefault(dest, PEStep()).recvs.append((name, words, bname if p in reach else "_scratch"))
        comp: Dict[PE, PEStep] = {}
        for pe, ops in st.ops.items():
            for name, flops, ins, outs in ops:
                comp.setdefault(pe, PEStep()).compute.append((name, {"flops": flops, "in": ["_".join(map(str, b)) for b in ins], "out": ["_".join(map(str, b)) for b in outs]}))
        steps.append(([sub] if sub else []) + ([comp] if comp else []))
        phases.append(phase)
    ex = ExpandedDF(S, steps, [])
    ex.mode = "switched"; ex.phases = phases
    return ex


def validate_switched(ex, verbose=True):
    import fabsim
    S = ex.sched; h, w = S.h, S.w
    f = F.SwitchFabric(h, w)
    res = f.allocate(ex.phases)
    if not res["ok"]:
        if verbose: print(f"  {S.name}: {res['why']}")
        return False, res, f
    problems = []
    for pi, phase in enumerate(ex.phases):
        tbl = f.route_table(pi)
        expected, got = {}, {}
        for sub in ex.steps[pi]:
            for pe, pst in sub.items():
                for name, direction, words, buf in pst.sends:
                    try:
                        dl = fabsim.inject(tbl, h, w, pe, f.color_of[name], fabsim.DIR[direction], (name, pe, buf))
                    except RuntimeError as e:
                        problems.append(f"phase {pi}: {e}"); continue
                    for d, pl in dl.items(): got.setdefault(d, []).extend(pl)
                for name, words, buf in pst.recvs:
                    expected.setdefault(pe, []).append((name, buf))
        for pe in set(expected) | set(got):
            e = sorted((n, b) for n, b in expected.get(pe, []) if b != "_scratch"); g = sorted((p[0], p[2]) for p in got.get(pe, []))
            # every needed block must arrive; extra arrivals must be exactly the ones the program drains into scratch
            missing = [t for t in e if t not in g]
            n_extra = len(g) - len(e); n_scratch = sum(1 for n, b in expected.get(pe, []) if b == "_scratch")
            if missing or n_extra != n_scratch:
                problems.append(f"phase {pi}: PE {pe} missing {missing[:2]} extra {n_extra} scratch {n_scratch}")
        if len(problems) > 5: break
    if verbose:
        print(f"  {S.name}: {len(ex.phases)} phases, colors={res['colors']}, max positions/PE/color={res['max_positions']} -> {'OK' if not problems else problems[:3]}")
    return not problems, res, f


def expand_dataflow_switched_lines(S: DF.DFSchedule):
    """Switched lowering following the official csl-examples Cholesky protocol: streams on one
    (axis, line, direction) share a color over time; to make every hand-over in-band-safe, the next
    source of that line/direction is added as an (extra, scratch) destination of the previous stream
    whenever it lies downstream of the previous source.  Hand-overs to an UPSTREAM source cannot be
    made safe this way and are left to the allocator (new color)."""
    ex = expand_dataflow_switched(S)
    # group streams by (axis, line, direction) in phase order
    seq: Dict[tuple, list] = {}
    for pi, phase in enumerate(ex.phases):
        for name, st in phase:
            parts = name.split("-")                       # s{si}-{axis}{line}-{d}-from{idx}
            axis_line, d, frm = parts[1], parts[2], int(parts[3][4:])
            axis = "row" if axis_line.startswith("row") else "col"; line = int(axis_line[3:])
            seq.setdefault((axis, line, d), []).append((pi, name, frm))
    added = 0
    for key, lst in seq.items():
        axis, line, d = key
        pos = 1 if d in ("E", "S") else -1
        for (pi, name, frm), (pj, name2, frm2) in zip(lst, lst[1:]):
            st = dict(ex.phases[pi])[name]
            def pe_at(p): return (line, p) if axis == "row" else (p, line)
            dest_pe = pe_at(frm2)
            if (frm2 - frm) * pos <= 0:
                continue                                    # next source upstream: cannot be covered in-band
            if dest_pe in st and F.RAMP in st[dest_pe][1]:
                continue                                    # already a destination
            # extend the stream to deliver (scratch) at the next source
            cur_far = max((p[1] if axis == "row" else p[0]) for p in st) if pos > 0 else min((p[1] if axis == "row" else p[0]) for p in st)
            far = max(cur_far, frm2) if pos > 0 else min(cur_far, frm2)
            dests = {(p[1] if axis == "row" else p[0]) for p, r in st.items() if F.RAMP in r[1] and F.RAMP not in r[0]} | {frm2}
            new_st = _line_stream(S.h, S.w, axis, line, frm, far, d, dests)
            ex.phases[pi] = [(n, new_st if n == name else s) for n, s in ex.phases[pi]]
            # program: the next source receives every block of the stream into scratch
            nblk = sum(1 for sub in ex.steps[pi] for pe, pst in sub.items() for n, *_ in pst.sends if n == name)
            for sub in ex.steps[pi]:
                if any(n == name for pe, pst in sub.items() for n, *_ in pst.sends):
                    sub.setdefault(dest_pe, PEStep()).recvs.extend([(name, S.b * S.b, "_scratch")] * nblk)
                    # relays that now sit between old far and the new source also receive nothing (relay only)
                    break
            added += 1
    ex.hand_over_dests_added = added
    return ex


# ============================================================================================
# SEGMENT lowering (2026-11-23): every comm becomes its own static route segment src -> farthest
# destination along the line (rx RAMP -> tx d at the source, rx opp(d) -> tx d at pass-through PEs,
# rx opp(d) -> tx RAMP at the destination; intermediate destinations tx {d, RAMP}).  Intermediate
# PEs' programs are not involved (hardware pass-through), so a k-hop send costs HOP + (k-1)*HOP_PT +
# words*LINK, not k store-and-forward stages.  Segments that share a PE with different roles get
# different colors (fabric.Fabric.allocate packs compatible ones); a PE may receive on <= MAX_Q
# colors and send on <= MAX_Q colors (input/output queues 2..7), which is the resource rule that
# makes high fan-in trees infeasible -- the search must respect it (see reduce_tree / gemv_tree_search).
# Used for reduction trees (reduce_tree.py); multi-destination comms are supported when all
# destinations lie on one side of the source.
# ============================================================================================
def segment_streams(S: DF.DFSchedule):
    """one stream per (step, comm): name 'seg<step>_<src>_<dir>_<blk>'"""
    h, w = S.h, S.w
    out = []
    for si, st in enumerate(S.steps):
        for ci, (blk, src, axis, dests) in enumerate(st.comms):
            bname = "_".join(map(str, blk))
            if axis == "rect":
                # one multicast tree to a 2-D set of destinations: along the source's row, then down/up the columns
                # that hold destinations (every PE still has ONE rx direction on the color)
                cols = sorted({d[1] for d in dests}); stream = {}; y0 = src[0]
                for x in range(min(cols + [src[1]]), max(cols + [src[1]]) + 1):
                    pe = (y0, x); tx = set()
                    if x < max(cols + [src[1]]) and x >= src[1]: tx.add("E")
                    if x > min(cols + [src[1]]) and x <= src[1]: tx.add("W")
                    rows = sorted({d[0] for d in dests if d[1] == x})
                    if any(r > y0 for r in rows): tx.add("S")
                    if any(r < y0 for r in rows): tx.add("N")
                    if (y0, x) in dests: tx.add(F.RAMP)
                    rx = {F.RAMP} if x == src[1] else ({"W"} if x > src[1] else {"E"})
                    stream[pe] = F.R(rx, tx)
                    for sgn, d in ((1, "S"), (-1, "N")):
                        far = [r for r in rows if (r > y0) == (sgn > 0) and r != y0]
                        if not far: continue
                        end = max(far) if sgn > 0 else min(far)
                        r = y0 + sgn
                        while True:
                            txv = set()
                            if r != end: txv.add(d)
                            if (r, x) in dests: txv.add(F.RAMP)
                            stream[(r, x)] = F.R({OPP[d]}, txv)
                            if r == end: break
                            r += sgn
                out.append((f"seg{si}_{src[0]}x{src[1]}_R_{bname}", stream, si, src, "E" if max(cols) > src[1] else ("W" if min(cols) < src[1] else "S"), bname, list(dests), ci))
                continue
            if axis == "2d":
                # L-shaped static route per destination: row first, then column; the turn PE forwards
                # from one fabric direction to another without touching its program
                for d in dests:
                    path = []; y, x = src
                    while x != d[1]: nx = x + (1 if d[1] > x else -1); path.append(((y, x), "E" if nx > x else "W")); x = nx
                    while y != d[0]: ny = y + (1 if d[0] > y else -1); path.append(((y, x), "S" if ny > y else "N")); y = ny
                    assert path, "2d comm to itself"
                    stream: F.Stream = {}
                    for i, (pe, dr) in enumerate(path):
                        stream[pe] = F.R({F.RAMP} if i == 0 else {OPP[path[i - 1][1]]}, {dr})
                    stream[d] = F.R({OPP[path[-1][1]]}, {F.RAMP})
                    out.append((f"seg{si}_{src[0]}x{src[1]}_L_{d[0]}x{d[1]}_{bname}", stream, si, src, path[0][1], bname, [d], ci))
                continue
            line = src[0] if axis == "row" else src[1]
            idx = src[1] if axis == "row" else src[0]
            def pe_at(p): return (line, p) if axis == "row" else (p, line)
            dest_idx = sorted({(d[1] if axis == "row" else d[0]) for d in dests})
            for d, step_dir in ((("E", +1), ("W", -1)) if axis == "row" else (("S", +1), ("N", -1))):
                reach = [p for p in dest_idx if (p > idx) == (step_dir > 0)]
                if not reach: continue
                far = max(reach) if step_dir > 0 else min(reach)
                stream: F.Stream = {pe_at(idx): F.R({F.RAMP}, {d})}
                p = idx + step_dir
                while True:
                    if p == far: stream[pe_at(p)] = F.R({OPP[d]}, {F.RAMP}); break
                    stream[pe_at(p)] = F.R({OPP[d]}, {d, F.RAMP} if p in reach else {d})
                    p += step_dir
                out.append((f"seg{si}_{src[0]}x{src[1]}_{d}_{bname}", stream, si, src, d, bname, [pe_at(p) for p in reach], ci))
    return out


def expand_dataflow_segments(S: DF.DFSchedule, dynamic_queues: bool = False) -> ExpandedDF:
    """dynamic_queues: the receive colors of a PE are bound to its 6 input queues at RUNTIME (REBIND, the same pool
    protocol as the multicast lowering) instead of once at compile time, so a PE may receive on more than 6 colors
    over the program as long as at most 6 are in flight at once.  This is what makes the pass-through lowering
    usable for the block-cyclic factorisations (Cholesky n=128 on 8x8 needs 13 receive colors on some PEs)."""
    assert not DF.LITE
    import stream_fuse
    segs = segment_streams(S)
    by_step: Dict[int, list] = {}
    for sg in segs: by_step.setdefault(sg[2], []).append(sg)
    recvadd, addfwd, recvtile = stream_fuse.fusions3(S)
    stream_of = {}                                    # (pe, block name) -> segment stream name (for the consuming op)
    # an addfwd needs the later send to be ONE segment (one output queue); collect those and take them out of their step
    fused_send = {}                                   # (s', comm index, src) -> segment
    for (s, pe, X), (Y, s2, k) in list(addfwd.items()):
        cand = [sg for sg in by_step.get(s2, []) if sg[7] == k and sg[3] == pe]
        if len(cand) == 1: fused_send[(s2, k, pe)] = cand[0]
        else: del addfwd[(s, pe, X)]
    stale = set()
    steps = []; step_index = []
    for si, st in enumerate(S.steps):
        sub: Dict[PE, PEStep] = {}
        for name, stream, _, src, d, bname, dests, ci in by_step.get(si, []):
            if (si, ci, src) not in fused_send:
                sub.setdefault(src, PEStep()).sends.append((name, DIRNAME[d], S.words_of(_blk(bname)), bname))
            X = _blk(bname)
            for pe in dests:
                key = (si, pe, X)
                sub.setdefault(pe, PEStep()).rx_order.append(name)
                if key in addfwd:
                    Y, s2, k = addfwd[key]; osg = fused_send[(s2, k, pe)]
                    sub.setdefault(pe, PEStep()).addfwds.append((name, osg[0], DIRNAME[osg[4]], S.words_of(X), "_".join(map(str, Y))))
                    stale.add((pe, "_".join(map(str, Y))))
                elif key in recvadd:
                    sub.setdefault(pe, PEStep()).recvadds.append((name, S.words_of(X), "_".join(map(str, recvadd[key]))))
                elif key in recvtile:
                    sub.setdefault(pe, PEStep()).recvstreams.append((name, S.words_of(X), bname)); stream_of[(pe, bname)] = name
                else:
                    sub.setdefault(pe, PEStep()).recvs.append((name, S.words_of(X), bname))
        comp: Dict[PE, PEStep] = {}
        for pe, ops in st.ops.items():
            for name, flops, ins, outs in ops:
                if name == "add" and len(ins) == 2 and any(k[1] == pe and k[2] == ins[1] for k in recvadd): continue     # consumed from the fabric
                if name in ("view", "land"): continue              # 2-D view transfers: the send/receive IS the op (dataflow.view_name)
                args = {"flops": flops, "in": ["_".join(map(str, b)) for b in ins], "out": ["_".join(map(str, b)) for b in outs]}
                strm = {bn: stream_of[(pe, bn)] for bn in args["in"] if (pe, bn) in stream_of}
                if strm: args["streams"] = strm
                comp.setdefault(pe, PEStep()).compute.append((name, args))
        subs = ([sub] if sub else []) + ([comp] if comp else [])
        if subs: step_index.append(si); steps.append(subs)
    ex = ExpandedDF(S, steps, [(sg[0], sg[1]) for sg in segs])
    ex.mode = "segments"; ex.dynamic_queues = dynamic_queues
    ex.stale = stale; ex.fusion = {"recvadd": len(recvadd), "addfwd": len(addfwd), "recvtile": len(recvtile)}
    rep = getattr(S, "repeat", None)
    if rep is not None:
        ex.body_start_sub = next(k for k, si in enumerate(step_index) if si >= rep[0])      # first emitted step of the body (a step of view/land ops only emits nothing)
    return ex


def _holds_view(held, pe, buf: str) -> bool:
    """a PE holds every rectangular view (dataflow.view_name) of a block it holds"""
    if "@" not in buf: return False
    base = buf.split("@")[0]; coords = buf.split("_", 1)[1] if "_" in buf else ""
    return f"{base}_{coords}" in held.get(pe, set())


def _blk(bname: str):
    parts = bname.split("_"); return tuple([parts[0]] + [int(t) for t in parts[1:]])


def segment_queue_check(ex: ExpandedDF, color_of: Dict[str, int], max_q: int = 6):
    """the resource rule: per PE <= max_q distinct receive colors and <= max_q distinct send colors.
    With dynamic_queues the receive rule is per sub-step (the pool is rebound between sub-steps)."""
    recv, send = {}, {}
    dyn = getattr(ex, "dynamic_queues", False)
    for si, subs in enumerate(ex.steps):
        for ki, sub in enumerate(subs):
            for pe, pst in sub.items():
                for name, *_ in pst.sends: send.setdefault(pe, set()).add(color_of[name])
                for name, *_ in list(pst.recvs) + list(getattr(pst, "recvadds", [])) + list(getattr(pst, "addfwds", [])) + list(getattr(pst, "recvstreams", [])):
                    recv.setdefault((pe, si, ki) if dyn else pe, set()).add(color_of[name])
                for name, oname, *_ in getattr(pst, "addfwds", []): send.setdefault(pe, set()).add(color_of[oname])
    worst_r = max((len(v) for v in recv.values()), default=0); worst_s = max((len(v) for v in send.values()), default=0)
    return worst_r <= max_q and worst_s <= max_q, {"max_recv_colors": worst_r, "max_send_colors": worst_s}


# ============================================================================================
# RING lowering (2026-11-27, docs/color_ring_design.md): every multicast is a FULL-LINE FLOOD stream (source rx RAMP
# -> tx {both ways}; every other PE of the line rx one side -> tx {other side, RAMP}; the two ends sink), so the
# in-band SWITCH_ADV that closes it advances every PE of the line exactly once and the WSE-3 4-position RING puts
# PE p at ring[k mod 4] after k closes.  A colour is dedicated to one axis and carries, on each line, any
# 4-periodic sequence of sources (RingFabric); colours are therefore independent of the number of sources
# (chol cyclic: 3, lu: 6 -- vs h + w = 16 per-source).  Protocol rules (no elision, every stream closes; a PE
# waits its previous receive on a colour -- even a drain -- before it sources on it) live in emit_interp.
# ============================================================================================
def _flood_stream(h, w, axis, line, idx):
    st: F.Stream = {}
    n = w if axis == "row" else h
    fwd, bwd = (F.E, F.W) if axis == "row" else (F.S, F.N)
    def pe(p): return (line, p) if axis == "row" else (p, line)
    for p in range(n):
        if p == idx:
            tx = set()
            if p < n - 1: tx.add(fwd)
            if p > 0: tx.add(bwd)
            st[pe(p)] = F.R({F.RAMP}, tx)
        elif p > idx:
            st[pe(p)] = F.R({bwd}, {fwd, F.RAMP} if p < n - 1 else {F.RAMP})
        else:
            st[pe(p)] = F.R({fwd}, {bwd, F.RAMP} if p > 0 else {F.RAMP})
    return st


def expand_dataflow_ring(S: DF.DFSchedule) -> ExpandedDF:
    assert not DF.LITE
    h, w = S.h, S.w
    steps, phases = [], []
    for si, st in enumerate(S.steps):
        groups = _split_by_queue_budget(st.comms, h, w) or [[]]
        for gi, comms in enumerate(groups):
            sub: Dict[PE, PEStep] = {}; phase = []; seen = {}
            for blk, src, axis, dests in sorted(comms, key=lambda c: (c[2], c[1], c[0])):
                bname = "_".join(map(str, blk)); words = S.words_of(blk)
                line = src[0] if axis == "row" else src[1]; idx = src[1] if axis == "row" else src[0]
                name = f"s{si}.{gi}-{axis}{line}-from{idx}"
                if name not in seen:
                    seen[name] = _flood_stream(h, w, axis, line, idx); phase.append((name, seen[name]))
                sub.setdefault(src, PEStep()).sends.append((name, "BOTH", words, bname))
                dset = set(dests)
                for d in (seen[name].keys()):
                    if d == src: continue
                    sub.setdefault(d, PEStep()).recvs.append((name, words, bname if d in dset else "_scratch"))
            comp: Dict[PE, PEStep] = {}
            if gi == len(groups) - 1:
                for pe, ops in st.ops.items():
                    for name, flops, ins, outs in ops:
                        comp.setdefault(pe, PEStep()).compute.append((name, {"flops": flops, "in": ["_".join(map(str, b)) for b in ins], "out": ["_".join(map(str, b)) for b in outs]}))
            subs = ([sub] if sub else []) + ([comp] if comp else [])
            if subs:
                steps.append(subs); phases.append(phase)
    ex = ExpandedDF(S, steps, [])
    ex.mode = "ring"; ex.phases = phases
    return ex


def validate_ring(ex, verbose=True):
    """allocation by RingFabric, then the same injection check as validate_switched on the per-phase ring route tables"""
    import ring_colors
    f = ring_colors.RingFabric(ex.sched.h, ex.sched.w)
    res = f.allocate(ex.phases)
    if not res["ok"]:
        if verbose: print(f"  {ex.sched.name}: {res['why']}")
        return False, res, f
    import fabsim
    # a PE that listens on more than 6 colours over the program needs the runtime queue pool (REBIND), as segments do
    ex.dynamic_queues = res["max_colors_pe"] > MAX_RECV_COLORS
    S = ex.sched; h, w = S.h, S.w; problems = []
    for pi, phase in enumerate(ex.phases):
        tbl = f.route_table(pi); expected, got = {}, {}
        for sub in ex.steps[pi]:
            for pe, pst in sub.items():
                for name, direction, words, buf in pst.sends:
                    rx, tx = tbl[(pe, f.color_of[name])]
                    for d in tx:
                        if d == "RAMP": continue
                        try: dl = fabsim.inject(tbl, h, w, pe, f.color_of[name], d, (name, pe, buf))
                        except RuntimeError as e: problems.append(f"phase {pi}: {e}"); continue
                        for dd, pl in dl.items(): got.setdefault(dd, []).extend(pl)
                for name, words, buf in pst.recvs: expected.setdefault(pe, []).append((name, buf))
        for pe in set(expected) | set(got):
            e = sorted((n, b) for n, b in expected.get(pe, []) if b != "_scratch"); g = sorted((p[0], p[2]) for p in got.get(pe, []))
            missing = [t for t in e if t not in g]; n_scratch = sum(1 for n, b in expected.get(pe, []) if b == "_scratch")
            if missing or len(g) - len(e) != n_scratch:
                problems.append(f"phase {pi}: PE {pe} missing {missing[:2]} extra {len(g) - len(e)} scratch {n_scratch}")
        if len(problems) > 5: break
    if verbose:
        print(f"  {S.name}: {len(ex.phases)} phases, ring colours={res['colors']} (row {res['row_colors']}, col {res['col_colors']}), max queues/PE/phase={res['max_queues']}, colours/PE={res['max_colors_pe']}{' (dynamic queues)' if ex.dynamic_queues else ''} -> {'OK' if not problems else problems[:3]}")
    return not problems, res, f
