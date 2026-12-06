import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Critical-path (DAG / list-scheduling) cost model for dataflow schedules -- the replacement for the per-step-max
model, which cannot credit the pipelining the fabric actually achieves across steps (2.5-2.8x pessimistic on the
rank-1 Cholesky, 1.03-1.16x on the block schedules).

Event simulation over the schedule's own dependency structure, with per-PE serialisation:
  - a block delivery: ready(dest) = max(ready(block at src), pe_free(src)) + HOP*hops + words*LINK_W + TASK
  - an op on a PE: start = max(pe_free, all input blocks ready); end = start + kernel cycles + TASK
  - TASK = per-async-op / per-op control cost on the PE (the 'protocol tax'; carrier-dependent)
Constants start from the calibrated per-step model (H=233 per hop, LINK_W=19.9 per word on relay chains, localgen
kernel rates) and are refitted on the measured points below."""
import sys, heapq; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, dataflow as DF
DF.LITE = False

RATES = {"gemm": 1.07, "syrk": 1.07, "trsm": 2.6, "trsmrt": 2.6, "chol": 26.3, "add": 1.0, "matvec": 1.1,
         "ger": 2.8, "scale": 15.0, "pivot": 40.0}

# tile-kernel slowdown on silicon relative to tilegen.cost (batch4 G3 tile1 packages, CS-3 single PE: chol n=8 3,534 vs
# model 1,383, five dense kernels 2.3-2.6x; experiments/fit_dense.py refits it with the carrier constants).  1.0 = the model
# as written; the "silicon" constant set (cost_dag.SILICON) carries the fitted value.
TILE_SCALE = 1.0
# the constant set fitted on nine CS-3 dense points (experiments/fit_dense.py, 2026-12-01): rms log error 0.17 against
# 1.9-2.3x optimism of the lean set; the 2D-vs-2.5D decision at n=64 keeps its silicon direction under it.  Use as
# simulate(S, **{k: v for k, v in SILICON.items() if k != "TILE_SCALE"}) with TILE_SCALE set around the call.
# 2026-12-02: tilegen.TILE_COST = "measured" prices the tile kernels from the pe_bench fits (experiments/fit_tile.py), so
# the uniform factor is gone: TILE_SCALE=1.0 with the measured tile cost, rms log error 0.119 on the nine points with the
# carrier constants unchanged (the 0.170 of the factor-2.0 fit carried a bug: model_breakdown.KER priced LU's gemm_sub by
# the RATES fallback; fixed, that fit gives 0.115).  LINK_W=1 (one word per cycle, the link rate) would give 0.105; the
# unconstrained grid goes to LINK_W=0.5 / TASK=10 at its edge (0.102), not adopted.  2D-vs-2.5D at n=64 keeps its order.
# 2026-12-03: TASK 30 -> 60 refit with the 2-D tile constants (experiments/fit_outer.py, ten batch8/batch9 CS-3 points, rms 0.122)
# Zero-cost ops and synchronous receives (2026-12-03): a `view` is a rectangular alias of a frame emitted as nothing and
# a `land` is the frame update of the receives that wrote straight into its ghost ring (stencil_eq), so neither costs
# work or a TASK; a receive of a view block is a blocking @fmovs(mem, fabin) under emit_interp.SYNC_RECV (no completion
# task, no wait mask), so its arrival carries no destination TASK.  The dense schedules have neither, so the dense fit
# (fit_outer.py) is unchanged; the stencil models drop the protocol they were charged and the emitter does not pay.
FREE_OPS = ("view", "land")
SYNC_VIEW_RECV = True
SILICON = dict(HOP=1, LINK_W=1.5, TASK=45, relay=False, HOP_PT=5, contention=True, TILE_SCALE=1.0)
# ONE MODEL (2026-12-03, experiments/fit_unified.py): the constants above, with the dense tile constants of tilegen,
# sparse.py's sparse tile constants and the GEMV matvec/add rate below, are fitted together on 25 CS-3 points (10 dense
# batch8/9 + 5 batch11, 10 SpMV/SpMM batch2b, 5 f16 GEMV chains; 30 points): rms log error 0.105 (dense 0.115, sparse
# 0.092, GEMV 0.094).  Known residual: mirror_band placements run 13-14% slower than predicted (batch11).  Every
# search (layering / wc.py auto, spmv_extract and sparse.spmv_search, gemv_tree_search) ranks by predict().
RATES["matvec"] = RATES["add"] = 0.16
START = 0.0


def predict(S):
    """the one cost model: what every search ranks its candidates by.  A schedule with a repeated body
    (dataflow.set_repeat: the time steps of a stencil or an application) is priced over all its repetitions: one body
    unrolled, plus (T - 1) times the steady-state body (two unrolled bodies minus one), so pipelining across
    iterations is credited.  Until 2026-12-05 the body was priced once whatever T was."""
    rep = getattr(S, "repeat", None)
    if rep is not None and rep[1] > 1:
        import dataflow as DF
        p1, p2 = predict(DF.unroll(S, 1)), predict(DF.unroll(S, 2))
        return p1 + (rep[1] - 1) * (p2 - p1)
    kw = {k: v for k, v in SILICON.items() if k != "TILE_SCALE"}
    global TILE_SCALE
    ts = TILE_SCALE; TILE_SCALE = SILICON["TILE_SCALE"]
    try: return START + simulate(S, **kw)
    finally: TILE_SCALE = ts


def _is_view(blk):
    import dataflow as DF
    nm = blk.split("_")[0] if isinstance(blk, str) else blk[0]
    return isinstance(nm, str) and DF.parse_view(nm) is not None


def simulate(S, HOP=233.0, LINK_W=19.9, TASK=120.0, relay=True, HOP_PT=None, contention=False, overlap=None, send_wait=False, SEG=0.0, stats=None):
    """stats   : optional dict; filled with per-PE buckets {pe: {"work","task","seg","idle","posts"}} and "last_pe"
                (experiments/model_breakdown.py, 2026-11-30).  idle = time a PE's first op of a step waited for inputs.
       HOP     : endpoint cost of one transfer (send issue at the source + arrival/completion at the destination);
                on a store-and-forward relay chain it is also the per-hop cost.
       HOP_PT  : per-hop latency of a PASS-THROUGH (static route) transfer beyond the first hop; defaults to HOP
                (the pre-2026-11-23 behaviour).  Pass-through hops do not involve the intermediate PE's program,
                so this is a fabric constant (HPDC'24 model: ~1 cycle/hop); not yet calibrated on CS-3.
       contention : serialise words on every directed link along the path and at the destination's ramp port
                (HPDC'24's C and E/N terms); off = the earlier model (links and ports infinitely parallel).
       overlap : intra-PE compute/communication overlap, as the carriers do it since 2026-11-24 (WAITM: an op waits
                only for the transfers that touch its buffers).  False = the WAIT-all protocol: a PE's ops of a step
                start only after every receive of that step has completed on it.  Default: follows
                emit_interp.OVERLAP, so the model and the generated program agree.
       send_wait : (barrier protocol only) the WAIT-all also waits for the PE's own sends, which complete only once the
                receivers have drained them; off by default because the 8-point Cholesky fit was made without it.
       SEG     : per-wait overhead on a PE: every step in which the PE waits for receives costs it SEG cycles of
                suspend / completion-task / re-dispatch, on top of TASK per transfer.  Motivated by batch 1 (2026-11-25):
                the 8x8 GEMV trees were misranked with SEG=0 -- the depth-4 searched tree measured slowest (531) while
                the model (depth-free) had it fastest; a per-level cost is what the measured order needs."""
    if overlap is None:
        try:
            import emit_interp; overlap = emit_interp.OVERLAP
        except Exception: overlap = True
    if HOP_PT is None: HOP_PT = HOP
    def _acc(pe, k, v):
        if stats is not None and v: stats.setdefault(pe, {"work": 0.0, "task": 0.0, "seg": 0.0, "idle": 0.0, "posts": 0.0})[k] += v
    ready = {}                        # (block, pe) -> time available
    pe_free = {}                      # pe -> time the PE finishes its current work
    link_free = {}                    # (pe, dir) -> time the outgoing link of pe in direction dir is free
    port_free = {}                    # pe -> time the ramp (receive port) of pe is free
    for blk in S.initial: ready[(blk, S.home(blk))] = 0.0
    received = set()                  # (block, pe) delivered by a transfer (a relayed block is not hoisted: its send waits for its receive)
    words_of = S.words_of if hasattr(S, "words_of") else (lambda b: S.b * S.b)
    def path(src, d):
        """unit steps of the static route src -> d (row then column)"""
        out = []; y, x = src
        while x != d[1]: nx = x + (1 if d[1] > x else -1); out.append(((y, x), "E" if nx > x else "W")); x = nx
        while y != d[0]: ny = y + (1 if d[0] > y else -1); out.append(((y, x), "S" if ny > y else "N")); y = ny
        return out
    pe_before = {}                    # pe -> time it started the ops of the previous step (where hoisted posts execute)
    touched = {}                      # pe -> blocks its ops of the previous step read or wrote
    # streaming fusion (stream_fuse): a fused add costs no PE time beyond TASK, and a fused forward streams out as
    # the input streams in (cut-through), posted ahead of time
    try:
        import stream_fuse; recvadd, addfwd, recvtile = stream_fuse.fusions3(S) if overlap else ({}, {}, {})
    except Exception: recvadd, addfwd, recvtile = {}, {}, {}
    streamed_in = {(pe, X) for (s0, pe, X) in recvtile}          # tile-kernel inputs read straight from the queue
    # recvadd is keyed by the RECEIVE step s0; the add op may sit in a later step (the running example: send at step 1,
    # add at step 2).  Key the fusion by the add's own step so the pricing below finds it (2026-11-28; before this the
    # model charged a full in-memory add whenever the add trailed the receive by a step).
    fused_add_at = set()
    for (s0, pe, X) in recvadd:
        for s in range(s0, len(S.steps)):
            if any(name == "add" and len(ins) == 2 and ins[1] == X for name, flops, ins, outs in S.steps[s].ops.get(pe, [])):
                fused_add_at.add((s, pe, X)); break
    fused_send = {(s2, k, pe): X for (s, pe, X), (Y, s2, k) in addfwd.items()}
    pass
    for si, st in enumerate(S.steps):
        # communications of the step: each dest gets the block when the source had it and had time to send
        for k, (blk, src, axis, dests) in enumerate(st.comms):
            t0 = ready.get((blk, src))
            assert t0 is not None, f"{blk} not at {src}"
            if (si, k, src) in fused_send:
                X = fused_send[(si, k, src)]; w0 = words_of(X)
                send_start = max(0.0, ready[(X, src)] - w0 * LINK_W) + TASK     # the head of the sum leaves as the head of X arrives
            elif overlap and (blk, src) not in received and t0 <= pe_before.get(src, 0.0) and blk not in touched.get(src, ()):
                # hoisted post (lookahead 1): the carrier posts this send before the previous step's computes, since the
                # block was already produced and those computes do not touch it
                send_start = max(t0, pe_before.get(src, 0.0)); pe_free[src] = pe_free.get(src, 0.0) + TASK; _acc(src, "posts", TASK)
            else:
                send_start = max(t0, pe_free.get(src, 0.0)); _acc(src, "idle", send_start - pe_free.get(src, 0.0))
                pe_free[src] = send_start + TASK; _acc(src, "posts", TASK)   # posting the async send costs the source a little
            w = words_of(blk)
            # a multicast is ONE message on a tree of links: a link shared by several destinations carries it once
            # (review 2026-11-28; before, every destination re-occupied the shared links, so a row cast to 7 PEs
            # charged the first link seven times).  `passed` remembers the head time after each link of this message.
            passed = {}
            for d in sorted(dests, key=lambda d: abs(d[0] - src[0]) + abs(d[1] - src[1])):
                hops = abs(d[0] - src[0]) + abs(d[1] - src[1])
                if contention and relay:
                    # store-and-forward chain with link/port serialisation: every hop is a full transfer (HOP endpoint
                    # cost, the whole block on the link, the relaying PE's completion + re-post = TASK) before the next
                    t = send_start
                    for k, (pe, dr) in enumerate(path(src, d)):
                        if (pe, dr) in passed: t = passed[(pe, dr)]; continue
                        t = max(t + HOP, link_free.get((pe, dr), 0.0))
                        link_free[(pe, dr)] = t + w * LINK_W
                        t = t + w * LINK_W + TASK; passed[(pe, dr)] = t
                elif contention:
                    # cut-through: the head advances one hop per HOP_PT, each link is busy for w*LINK_W after the head
                    # passes; the first hop carries the endpoint cost HOP; the destination's ramp port serialises arrivals
                    t = send_start
                    for k, (pe, dr) in enumerate(path(src, d)):
                        if (pe, dr) in passed: t = passed[(pe, dr)]; continue
                        t = max(t + (HOP if k == 0 else HOP_PT), link_free.get((pe, dr), 0.0))
                        link_free[(pe, dr)] = t + w * LINK_W; passed[(pe, dr)] = t
                    t = max(t, port_free.get(d, 0.0)) + w * LINK_W
                    port_free[d] = t
                    t = t + (0.0 if SYNC_VIEW_RECV and _is_view(blk) else TASK)
                else:
                    # relay: store-and-forward per hop (each hop re-sends the whole block); pass-through: pipelined
                    lat = hops * (HOP + w * LINK_W) if relay else (HOP + (hops - 1) * HOP_PT + w * LINK_W)
                    t = send_start + lat + TASK                      # receive completion task at the destination
                ready[(blk, d)] = max(ready.get((blk, d), 0.0), t); received.add((blk, d))
                if not overlap:
                    pe_free[d] = max(pe_free.get(d, 0.0), t)     # WAIT-all: the PE idles until every receive of the step is in
                    if send_wait: pe_free[src] = max(pe_free.get(src, 0.0), t)   # ... and the source until its send has been drained by every receiver
        # ops of the step: each PE runs its ops in order after its inputs are present.  (With overlap the receive
        # completion handling is not charged to the PE: it runs at the next wait, inside the TASK already in the
        # arrival time -- optimistic by at most TASK per received block.)
        pe_before = dict(pe_free); touched = {}
        # SEG: the wait / segment-protocol overhead of a PE that receives in this step.  It is paid once the awaited
        # data is in (review 2026-11-28: charging it before the arrival let the latency swallow it, and the extractor's
        # DP charges it after the arrival): the PE's first op of the step starts at max(free, inputs ready) + SEG; a
        # PE with receives and no ops pays it after its last arrival of the step.
        seg_due = set(); arrival_max = {}
        if SEG:
            for blk, src, axis, dests in st.comms:
                for d in dests: seg_due.add(d); arrival_max[d] = max(arrival_max.get(d, 0.0), ready.get((blk, d), 0.0))
        for pe, ops in st.ops.items():
            touched[pe] = {b for name, flops, ins, outs in ops for b in list(ins) + list(outs)}
            for name, flops, ins, outs in ops:
                start = max([pe_free.get(pe, 0.0)] + [ready.get((b, pe), 0.0) for b in ins])
                if name in FREE_OPS:          # emitted as nothing: outputs ready when the inputs are, the PE is not held
                    for b in outs: ready[(b, pe)] = max(ready.get((b, pe), 0.0), start)
                    continue
                seg_add = SEG if pe in seg_due else 0.0; seg_due.discard(pe)       # paid once per step, on the first op
                _acc(pe, "idle", start - pe_free.get(pe, 0.0)); _acc(pe, "seg", seg_add)
                start += seg_add
                if name == "add" and len(ins) == 2 and (si, pe, ins[1]) in fused_add_at:
                    end = max(ready.get((ins[1], pe), 0.0), ready.get((ins[0], pe), 0.0)) + TASK   # the add rode on the stream
                    for b in outs: ready[(b, pe)] = end
                    pe_free[pe] = max(pe_free.get(pe, 0.0), start) + TASK; _acc(pe, "task", TASK)          # only the post
                    continue
                oc = getattr(S, "op_cycles", None)
                if oc:
                    try: cyc = oc(name, ins, outs, pe)
                    except TypeError: cyc = oc(name, ins, outs)
                else: cyc = None
                work = (cyc if cyc is not None else flops * RATES.get(name, 1.0)) * TILE_SCALE
                strm = [b for b in ins if (pe, b) in streamed_in]
                if strm:
                    # streamed inputs: the op may start when the first stream's HEAD is in (tail - words*LINK_W) and
                    # the others' arrival overlaps the work; it cannot finish before the last tail
                    heads = [ready.get((b, pe), 0.0) - words_of(b) * LINK_W for b in strm]
                    tails = [ready.get((b, pe), 0.0) for b in strm]
                    # (SEG is added to the head-based start, so the overlap of the streamed tail with the work survives)
                    start = max([pe_free.get(pe, 0.0)] + [ready.get((b, pe), 0.0) for b in ins if b not in strm] + [min(heads)]) + seg_add
                    end = max(start + work, max(tails)) + TASK
                else:
                    end = start + work + TASK
                _acc(pe, "work", work); _acc(pe, "task", TASK); _acc(pe, "idle", end - TASK - work - start)
                pe_free[pe] = end
                for b in outs: ready[(b, pe)] = end
        for pe in seg_due:
            _acc(pe, "idle", max(0.0, arrival_max.get(pe, 0.0) - pe_free.get(pe, 0.0))); _acc(pe, "seg", SEG)
            pe_free[pe] = max(pe_free.get(pe, 0.0), arrival_max.get(pe, 0.0)) + SEG
    if stats is not None: stats["last_pe"] = max(pe_free, key=pe_free.get); stats["makespan"] = max(pe_free.values())
    return max(pe_free.values())

if __name__ == "__main__":
    meas = {("2d", 64): 101899, ("2d", 128): 256488, ("2d", 192): 473371, ("25", 64): 119904, ("25", 128): 342220,
            ("r1", 64): 118376, ("r1", 128): 317652, ("blk", 128): 274305}
    def sched(kind, n):
        if kind == "2d": return DF.chol_2d(8, 8, n, 8)
        if kind == "25": return DF.chol_25d(8, 8, n, 8, 2, 2)
        if kind == "r1": return DF.chol_rank1(8, n)
        return DF.chol_2d(8, 8, n, 8, layout="blocked")
    # fit HOP, LINK_W, TASK by coarse grid search on the 8 CS-3 points (relay lowering)
    best = None
    for HOP in (100, 150, 200, 250, 300):
        for LINK in (5, 10, 15, 20):
            for TASK in (50, 100, 150, 200, 300):
                errs = []
                for (k, n), y in meas.items():
                    p = simulate(sched(k, n), HOP, LINK, TASK); errs.append(np.log(p / y))
                rms = float(np.sqrt(np.mean(np.square(errs))))
                if best is None or rms < best[0]: best = (rms, HOP, LINK, TASK)
    rms, HOP, LINK, TASK = best
    print(f"DAG model fit on 8 CS-3 Cholesky points: HOP={HOP} LINK_W={LINK} TASK={TASK}  rms log-error {rms:.3f}")
    for (k, n), y in meas.items():
        p = simulate(sched(k, n), HOP, LINK, TASK)
        print(f"  {k:3s} n={n}: measured {y:>8,} predicted {p:>9,.0f}  x{p / y:.2f}")
    print("\nwhat the DAG model says about the lean carrier (TASK -> 30) and about block size on it:")
    for b in (4, 8, 16):
        for TASKc in (TASK, 30):
            try: print(f"  chol_2d n=128 b={b} TASK={TASKc}: {simulate(DF.chol_2d(8, 8, 128, b), HOP, LINK, TASKc):,.0f}")
            except Exception as e: print("  b", b, "n/a", str(e)[:40])
    print(f"  rank-1 official strategy n=128 TASK=30: {simulate(DF.chol_rank1(8, 128), HOP, LINK, 30):,.0f}   (hand-written measured 173,449)")
