import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Streaming fusion: which receives of a schedule can be consumed straight from the fabric (2026-11-24).

The mapping IR says "block X moves to p, then p computes add(Y, X)".  On the WSE the add can read X from the
input queue while it arrives (a fabric DSD as operand), and if Y's only later use is one send, the result can go
straight to the output queue as it is produced -- the chain of such PEs is a pipelined (cut-through) reduction:
latency ~ B + k instead of k * B.  Both are pure LOWERING decisions, so the schedule, the verifier and the tree
search stay as they are; this module is the one place the rule lives, used by the lowering (expand_df.segments)
and by the cost model (cost_dag) so that they agree.

  recvadd[(s, p, X)] = Y      step s: p receives X and its only use at p is an in-place add(Y, X) (same or a later step,
                               with nothing at p touching Y in between: the add then happens at arrival)
  addfwd[(s, p, X)]  = (Y, s', k)   ... and Y's only later use at p is the k-th comm of step s' (a send of Y);
                               the receive, the add and that send collapse into one streaming op in step s

Rules kept deliberately strict (a wrong fusion is silent data corruption): X must be received exactly once at p,
appear in no other op and no comm from p; Y must not be read or written at p after step s except by that one
comm, must not be declared final at p (S.final_at), and must not be sent from p again.  After an addfwd the
memory copy of Y at p is STALE (the sum went to the fabric); the lowering reports these as ex.stale so the host
check does not compare them."""
import sys; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)

ENABLED = True


def fusions(S):
    """-> (recvadd, addfwd) as described above; empty when ENABLED is False"""
    return fusions3(S)[:2]


def _uses(S):
    uses = {}
    def use(pe, blk, s, kind, info=None): uses.setdefault((pe, blk), []).append((s, kind, info))
    for s, st in enumerate(S.steps):
        for k, (blk, src, axis, dests) in enumerate(st.comms):
            use(src, blk, s, "send", k)
            for d in dests: use(d, blk, s, "recv", k)
        for pe, ops in st.ops.items():
            for j, (name, flops, ins, outs) in enumerate(ops):
                for b in ins: use(pe, b, s, "in", (j, name))
                for b in outs: use(pe, b, s, "out", (j, name))
    return uses


def single_use_receives(S):
    """{(pe, block)}: received exactly once at pe and read by exactly one op there, nothing else (so the op may
    consume it straight from the input queue)"""
    out = set()
    for (pe, blk), ux in _uses(S).items():
        if sorted(k for _, k, _ in ux) == ["in", "recv"] and not (blk in S.initial and S.home(blk) == pe): out.add((pe, blk))
    return out


def fusions3(S):
    """-> (recvadd, addfwd, recvtile).  recvtile[(s0, p, X)] = (s, j): p receives X at step s0 and its only use is
    the op j of step s whose tilegen kernel declares that argument as a fabric stream (Kernel.streams): the op
    reads X straight from the input queue when it runs."""
    recvadd, addfwd, recvtile = {}, {}, {}
    if not ENABLED or not hasattr(S, "steps"):
        return recvadd, addfwd, recvtile
    # uses of every (pe, block): list of (step, kind, info)   kind: 'recv' | 'in' | 'out' | 'send'
    uses = {}
    def use(pe, blk, s, kind, info=None): uses.setdefault((pe, blk), []).append((s, kind, info))
    for s, st in enumerate(S.steps):
        for k, (blk, src, axis, dests) in enumerate(st.comms):
            use(src, blk, s, "send", k)
            for d in dests: use(d, blk, s, "recv", k)
        for pe, ops in st.ops.items():
            for j, (name, flops, ins, outs) in enumerate(ops):
                for b in ins: use(pe, b, s, "in", (j, name))
                for b in outs: use(pe, b, s, "out", (j, name))
    # blocks whose final value must stay in memory at a PE (checked by the host); the schedule may declare them
    final_at = set(getattr(S, "final_at", set()))
    tile_of = getattr(S, "tile_of", {}); tiles = getattr(S, "tiles", {}); tile_key = getattr(S, "tile_key", None)
    for s, st in enumerate(S.steps):
        for pe, ops in st.ops.items():
            for j, (name, flops, ins, outs) in enumerate(ops):
                if tile_of and tile_key:
                    blks = list(outs) + [x for x in ins if x not in outs]
                    key = tile_key(name, pe, ins, outs)
                    if key is not None:
                        K = tiles[tile_of[key]]
                        for pos, arr in enumerate(K.args()):
                            if arr not in getattr(K, "streams", {}): continue
                            X = blks[pos]
                            if X in outs: continue
                            ux = uses.get((pe, X), [])
                            if sorted(k for _, k, _ in ux) != ["in", "recv"]: continue
                            s0 = next(ss for ss, k, _ in ux if k == "recv")
                            if s0 > s or (X in S.initial and S.home(X) == pe): continue
                            recvtile[(s0, pe, X)] = (s, j)
                if name != "add" or len(ins) != 2 or len(outs) != 1 or ins[0] != outs[0]: continue
                Y, X = ins
                ux = uses.get((pe, X), [])
                # X: exactly one receive (at step s0 <= s) and this add, nothing else, not home-initial
                if sorted(k for _, k, _ in ux) != ["in", "recv"]: continue
                s0 = next(ss for ss, k, _ in ux if k == "recv")
                if s0 > s or (X in S.initial and S.home(X) == pe): continue
                # the add then happens at arrival (step s0): legal only if nothing at pe touches Y in between except
                # other in-place adds into Y (commutative; the carrier serialises them on the buffer)
                between = [(ss2, k, info) for ss2, k, info in uses.get((pe, Y), []) if ss2 >= s0 and (ss2 < s or (ss2 == s and info[0] < j))]
                if any(k == "send" or info[1] != "add" for ss2, k, info in between): continue
                recvadd[(s0, pe, X)] = Y
                # Y afterwards: exactly one send, nothing else
                later = [(ss, k, info) for ss, k, info in uses.get((pe, Y), []) if ss > s]
                same_step_after = [(ss, k, info) for ss, k, info in uses.get((pe, Y), []) if ss == s and k in ("in", "out") and info[0] > j]
                if (pe, Y) in final_at or same_step_after: continue
                if len(later) == 1 and later[0][1] == "send":
                    ss, _, k = later[0]
                    if len(S.steps[ss].comms[k][3]) >= 1:
                        addfwd[(s0, pe, X)] = (Y, ss, k)
    return recvadd, addfwd, recvtile


def summary(S):
    ra, af, rt = fusions3(S)
    return {"recvadd": len(ra), "addfwd": len(af), "recvtile": len(rt), "adds": sum(1 for st in S.steps for ops in st.ops.values() for o in ops if o[0] == "add")}
