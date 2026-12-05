"""Interpreter-style CSL emission (WSE-3, SDK 1.4) shared by the 3D family and the dataflow
kernels.  Per-PE instruction table (flattened 1-D comptime array, 8 x i16 per instruction):
   1 GEMM   C_off A_off B_off bm bk bn       C += A*B
   2 TRSM   X_off L_off B_off b              X = L^{-1} B          (left, lower)
   3 CHOL   L_off A_off b                    L = chol(A)
   4 ADD    dst_off src_off words            dst += src
   5 SEND   q off words                      fabout on output queue q (color bound at comptime)
   6 RECV   q off words                      fabin from input queue q into store[off..]
   8 WAIT                                    step boundary: all async ops issued since the last WAIT done
  28 RECVADD q off words ut                  store[off..] += fabin on queue q   (the add reads the stream: no landing)
  29 ADDFWD  qin qout off words ut           fabout(qout) = fabin(qin) + store[off..]   (pipelined chain reduction)
  27 WAITM  mask                             wait only for the async ops whose queue bits are in `mask`
                                             (bit i = input queue QBASE+i, bit MAX_Q+i = output queue QBASE+i);
                                             the other outstanding ops keep running -> compute/communication overlap
   9 END                                     record cycles, release the host
  10 GEMMN  C_off A_off B_off bm bk bn       C -= A*B
  11 GEMMNT C_off A_off B_off bm bk bn       C -= A*B^T
  12 TRSMRT X_off L_off B_off b              X = B L^{-T}
  13 REBIND q color                          bind input queue q to `color` at runtime (queue must be
                                             empty: always preceded by a WAIT) -- SDK topic 16 idiom
No switch positions, no control wavelets: every color has one static route per PE.
Each PE binds its (at most 4) receive colors to input queues and (at most 4) send colors to
output queues at comptime; every async op uses its own microthread id."""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
from typing import Dict, List, Tuple
import os, json, re
import sys
sys.path.insert(0, _ROOT)
import fabric as F, dataflow as DF

STMT_KERNELS = []        # kernelgen.Spec list of the schedule being emitted (op 40 dispatches by index); set by gen_lean
STMT_KERNEL_OF = {}      # op name -> index into STMT_KERNELS
OP = {"GEMM": 1, "TRSM": 2, "CHOL": 3, "ADD": 4, "SEND": 5, "RECV": 6, "CTRL": 7, "WAIT": 8, "END": 9, "GEMMN": 10, "GEMMNT": 11, "TRSMRT": 12, "REBIND": 13, "MATVEC": 14, "PIVOT": 15, "SCALE": 16, "GER": 17,
      "HALO": 18, "STENCIL": 19, "LOOPSTART": 20, "LOOPEND": 21, "TRANSPOSE": 22, "HALO_EW": 23, "HALO_NS": 24, "STENCIL9": 25, "TILE": 26,
      "WAITM": 27, "RECVADD": 28, "ADDFWD": 29, "SPMV": 30, "SPMM": 31, "SPMV_COO": 32, "SPMM_COO": 33, "SPMV_ELL": 34, "SPMM_ELL": 35, "SPMV_DIA": 36, "SPMM_DIA": 37, "SEND2": 38, "RECV2": 39, "STMT": 40, "RECVS": 41, "RECV2S": 42, "RECVADDS": 43, "ADDFWDS": 44, "SENDS": 45, "SEND2S": 46}
DIRS = {"E": "EAST", "W": "WEST", "N": "NORTH", "S": "SOUTH", "RAMP": "RAMP"}
MAX_Q = 6
MAX_OUTSTANDING = 6          # usable microthreads on wse3 are 2..7
QBASE = 2                    # queues 0/1 are reserved by memcpy on wse3
UTS = list(range(2, 8))      # microthread ids
STORE_MAPS: Dict = {}
# Intra-PE compute/communication overlap (2026-11-24).  OVERLAP=True: a compute op waits (WAITM) only for the
# receives that write its inputs/outputs and the sends that still read its outputs; every other transfer keeps
# running while the PE computes.  False: the earlier protocol, one WAIT-all per round of transfers.
OVERLAP = True
# 2-D view transfers (dataflow.view_name): (store offset, words) -> (rows, cols, row stride) of the rectangle a send
# reads / a receive lands into; filled per PE by program_df, consulted by AsyncTracker.post (2026-11-26)
VIEW_GEOM: Dict[Tuple[int, int], Tuple[int, int, int, int, int]] = {}      # (rows, cols, row stride, frames, frame stride)


def _span(g):
    """words from the first to the last element of a view (hazard extent)"""
    nr, nc, st_, nf, fs = g
    return (nf - 1) * fs + (nr - 1) * st_ + nc
MAX_VIEW4D_INFLIGHT = 2


def view_is_1d(g):
    """a single-frame one-row or one-column view is a mem1d_dsd (VIEW_1D); a bundle view is always mem4d"""
    return VIEW_1D and g[3] == 1 and (g[0] == 1 or g[1] == 1)
SYNC_RECV = __import__("os").environ.get("WL_SYNC_RECV", "1") != "0"   # A/B switch WL_SYNC_RECV=0 (2026-12-03); synchronous receive segment (2026-12-02): a landing receive posted in its own sub-step is a BLOCKING
                        # fabric-to-memory move (no microthread, no completion task, no step-task round trip), the form of
                        # Tungsten's sendrecv and MeshGEMV's @faddh.  Sends stay asynchronous (every PE posts its sends before it
                        # blocks, so no two PEs wait on each other).  Lookahead posting of receives is off under it.
SYNC_TAIL_SEND = __import__("os").environ.get("WL_SYNC_TAIL_SEND", "1") != "0"   # A/B switch WL_SYNC_TAIL_SEND=0; (2026-12-03) a send after the PE's last receive, outside a loop, is a BLOCKING memory-to-fabric move
                        # (SENDS 45, MeshGEMV's leaf @fmovh): nothing after it waits on another PE, so blocking cannot deadlock,
                        # and the PE's finish no longer waits for a completion task (the leaves of a reduction tree)
# buffered blocking sends (2026-12-04): a send of at most SEND_BUF_WORDS words is a BLOCKING memory-to-fabric move
# anywhere (loops included): it completes into the fabric buffers between the two PEs without the receiver taking part,
# so it cannot wait on another PE, and being blocking it holds no microthread, needs no completion task and leaves no
# write-after-read hazard on its buffer.  A halo exchange round then has nothing outstanding, and the segment boundary
# after it disappears (emit_df_unrolled merges boundaries that wait for nothing): a time step is straight-line code.
# The capacity is an assumption of the fabric (router + input-queue buffering) checked on the SDK 2.10 simulator
# (batch18); WL_SEND_BUF_WORDS=0 restores the batch17 form (async sends with completion tasks).
SEND_BUF_WORDS = int(__import__("os").environ.get("WL_SEND_BUF_WORDS", "16"))
def view_words(g): return g[0] * g[1] * g[3]
SYNC_FUSED = True       # the fused receives too (Y += stream, out = in + Y): the blocking @fadds of a reduction level (MeshGEMV form)
BATCH_WAIT = True       # phase fusion (2026-12-02): one WAIT for every hazard of a sub-step's transfers before the first post, so an
                        # exchange round is one segment (per-post waits split a 4-transfer halo round into up to four segments)
VIEW_1D = True          # one-row / one-column halo views as mem1d_dsd (see VIEW_DSDS); False = every view mem4d (the batch4b form)
HOIST = True       # lookahead 1: post the next sub-step's transfers before this sub-step's computes


class Store:
    def __init__(self, alignment=1):
        assert alignment >= 1
        self.alignment = alignment
        self.off = 0; self.map: Dict[str, Tuple[int, int]] = {}

    def get(self, name: str, words: int) -> int:
        if name not in self.map:
            self.off = (self.off + self.alignment - 1) // self.alignment * self.alignment
            self.map[name] = (self.off, words); self.off += words
        return self.map[name][0]


def ins(op, *args):
    a = list(args) + [0] * (7 - len(args))
    return [OP[op]] + a[:7]


def emit_rounds(prog, sends, recvs):
    """sends: list of (oq, off, words); recvs: list of (iq, off, words), both in FIFO order per queue.
    Each queue (and its microthread) may carry only one outstanding async op between WAITs, so the
    ops are issued in rounds: round r takes the r-th op of every queue, then WAIT."""
    from collections import defaultdict
    by_oq, by_iq = defaultdict(list), defaultdict(list)
    for q, off, words in sends: by_oq[q].append((off, words))
    for q, off, words in recvs: by_iq[q].append((off, words))
    rounds = max([len(v) for v in by_oq.values()] + [len(v) for v in by_iq.values()] + [0])
    for r in range(rounds):
        ops = []
        # sends first: when a round has to be split (> MAX_OUTSTANDING ops), a PE must never wait on its
        # receives before all its sends of the step are posted (halo exchange deadlocked on this, 2026-11-24)
        for q, lst in sorted(by_oq.items()):
            if r < len(lst): ops.append(ins("SEND", q, lst[r][0], lst[r][1]))
        for q, lst in sorted(by_iq.items()):
            if r < len(lst): ops.append(ins("RECV", q, lst[r][0], lst[r][1]))
        # at most MAX_OUTSTANDING async ops between two WAITs (one microthread each, a4 = microthread id)
        for i in range(0, len(ops), MAX_OUTSTANDING):
            chunk = ops[i:i + MAX_OUTSTANDING]
            for k, row in enumerate(chunk): row[4] = UTS[k]
            prog.extend(chunk); prog.append(ins("WAIT"))


def _blk(bname: str):
    parts = bname.split("_"); return tuple([parts[0]] + [int(t) for t in parts[1:]])


def qbit(kind: str, q: int) -> int:
    """completion bit of an async op on queue q: input queues take bits 0..MAX_Q-1, output queues MAX_Q..2*MAX_Q-1"""
    return (q - QBASE) if kind == "recv" else MAX_Q + (q - QBASE)


class AsyncTracker:
    """Static model of one PE's outstanding async transfers, used to place WAITM instructions.
    An outstanding op is keyed by its queue bit (a queue carries one async op at a time); it holds a microthread
    until the program has waited for it.  Rules (all decided at emission time, the program is straight-line):
      post(send on buf)   waits for: an older op on the same queue; receives still writing `buf`; a free microthread
      post(recv into buf) waits for: an older op on the same queue; receives writing `buf`; sends still reading `buf`
      before a compute    waits for: receives writing any of its buffers; sends reading any buffer it writes
    When no microthread is free the oldest outstanding op is waited for (sends are posted before receives in a
    sub-step, so the oldest is a send whose receiver posts its receive in the same sub-step -- the same discipline
    the WAIT-all rounds relied on)."""
    def __init__(self, prog: list):
        self.prog = prog
        self.out: Dict[int, Tuple[int, str, int, int, bool]] = {}   # bit -> (ut, kind, off, words, has runtime completion bit)
        self.free = list(UTS)
        self._view4 = set()                                           # (off, span) of posted rectangular (mem4d) views
        self._geom_of = {}                                            # bit -> (nr, nc, stride) of the view it transfers

    @staticmethod
    def _ovl(a0, aw, b0, bw):
        return a0 < b0 + bw and b0 < a0 + aw

    @staticmethod
    def _rect_ovl(a_off, ga, b_off, gb):
        """two views of one frame (same row stride): overlap of their row and column ranges.  The offset difference
        splits into rows x stride + columns in up to two ways (|columns| < stride); overlap if either way overlaps."""
        (nra, nca, s), (nrb, ncb, _) = ga, gb
        d = b_off - a_off; out = False
        for dr in (d // s, -((-d) // s)):
            dc = d - dr * s
            if (0 < dr + nrb and dr < nra) and (0 < dc + ncb and dc < nca): out = True
        return out

    def conflicts(self, off, words, writes: bool):
        """outstanding ops that must complete before an access to [off, off+words): every receive overlapping it,
        and -- if the access writes -- every send overlapping it.  Two 2-D views of the same frame are tested as
        rectangles (2026-12-01: the bounding-span test made every halo transfer of a tile wait for the previous one,
        one transfer per segment; hand-written stencils post all halos at once); otherwise a view is its bounding span."""
        g = VIEW_GEOM.get((off, words)); span = _span(g) if g else words
        out = []
        for b, (ut, kind, o, w, rt) in self.out.items():
            if not (kind == "recv" or writes): continue
            go = self._geom_of.get(b)
            if g and go and g[2] == go[2] and g[3] == go[3] and g[4] == go[4] and abs(o - off) < max(g[4], 1) if g and go and g[3] > 1 else (g and go and g[2] == go[2] and g[3] == 1 and go[3] == 1):
                # same row stride (and, for bundles, the same frames): two rectangles of one frame, tested as rectangles
                hit = self._rect_ovl(off, g[:3], o, go[:3])
            else: hit = self._ovl(off, span, o, w)
            if hit: out.append(b)
        return out

    def wait_all(self):
        if any(kind != "stream" for (ut, kind, off, w, rt) in self.out.values()):
            self.prog.append(ins("WAIT"))
            freed = set()
            for b in list(self.out):
                ut, kind = self.out[b][0], self.out[b][1]
                if kind == "stream": continue                   # reservations survive a WAIT (nothing to complete)
                self.out.pop(b); self._geom_of.pop(b, None)
                if ut is not None and ut not in freed: self.free.append(ut); freed.add(ut)

    def wait(self, bits):
        bits = [b for b in dict.fromkeys(bits) if b in self.out]
        if not bits: return
        mask = 0; freed = set()
        for b in bits:
            ut, kind, off, w, rt = self.out.pop(b); self._geom_of.pop(b, None)
            if rt: mask |= 1 << b
            if ut is not None and ut not in freed: self.free.append(ut); freed.add(ut)
        # an op occupying two queues (ADDFWD) is released with its companion bit
        for b2, (ut, kind, off, w, rt) in list(self.out.items()):
            if ut in freed: self.out.pop(b2)
        if mask: self.prog.append(ins("WAITM", mask))

    def prewait(self, posts):
        """BATCH_WAIT: the union of what post() would wait for over all `posts` of a sub-step (queue reuse, buffer
        hazards, microthreads, the 4-D view limit), waited once.  posts: [(kind, q, off, words, qout)]"""
        need = []; n_ut = 0; n4 = 0
        for kind, q, off, words, qout in posts:
            bit = qbit("send" if kind == "send" else "recv", q)
            if bit in self.out and self.out[bit][1] != "stream": need.append(bit)
            if kind == "addfwd":
                ob = qbit("send", qout)
                if ob in self.out: need.append(ob)
            need += self.conflicts(off, words, writes=(kind in ("recv", "recvadd")))
            if SYNC_RECV and (kind == "recv" or (SYNC_FUSED and kind in ("recvadd", "addfwd"))): continue   # blocking: no microthread, nothing outstanding
            n_ut += 1
            g = VIEW_GEOM.get((off, words))
            if g and kind in ("send", "recv") and not view_is_1d(g): n4 += 1
        need = [b for b in dict.fromkeys(need) if b in self.out]
        # microthreads: after the waits above, (free + freed) must cover the posts; take the oldest outstanding for the rest
        freed_uts = {self.out[b][0] for b in need if self.out[b][0] is not None}
        avail = len(self.free) + len(freed_uts - set(self.free))
        for b, (ut, kind, o, w, rt) in self.out.items():
            if avail >= n_ut: break
            if kind == "stream" or b in need: continue
            need.append(b); avail += 1
        live4 = [b for b, (ut_, k_, o_, w_, rt_) in self.out.items() if (o_, w_) in self._view4 and b not in need]
        over = len(live4) + n4 - MAX_VIEW4D_INFLIGHT
        if over > 0: need += live4[:over]
        self.wait(need)

    def post(self, kind: str, q: int, off: int, words: int, qout: int = None):
        """kind: send | recv | recvadd (Y += stream, writes off) | addfwd (stream + Y -> qout, reads off)"""
        bit = qbit("send" if kind == "send" else "recv", q)
        assert not (bit in self.out and self.out[bit][1] == "stream"), f"input queue {q} is reserved for a pending stream"
        need = [bit] if bit in self.out else []
        if kind == "addfwd":
            ob = qbit("send", qout); need += [ob] if ob in self.out else []
        need += self.conflicts(off, words, writes=(kind in ("recv", "recvadd")))
        self.wait(need)
        if not self.free:
            self.wait([next(iter(self.out))])
        ut = self.free.pop(0)
        self.out[bit] = (ut, "recv" if kind in ("recv", "recvadd") else "send", off, words, True)
        if kind == "addfwd":
            self.out[qbit("send", qout)] = (ut, "send", off, words, False)   # no completion bit of its own
        g = VIEW_GEOM.get((off, words))
        if g and kind in ("send", "recv") and not view_is_1d(g):
            # a rectangular (mem4d) view costs about four DSRs while in flight: at most MAX_VIEW4D_INFLIGHT of them
            # outstanding, the oldest is waited for first (batch5 A, 2026-12-01: four 4-D halo views in flight failed SS<=16)
            live4 = [b for b, (ut_, k_, o_, w_, rt_) in self.out.items() if b != bit and (o_, w_) in self._view4]
            if len(live4) >= MAX_VIEW4D_INFLIGHT: self.wait(live4)      # all of them at once: one segment boundary, not one per post
            self._view4.add((off, _span(g)))
        if kind == "addfwd": self.prog.append(ins("ADDFWD", q, qout, off, words, ut))
        elif g and kind in ("send", "recv"):
            nr, nc, stride, nf, fs = g
            self.out[bit] = (ut, "recv" if kind == "recv" else "send", off, _span(g), True)     # hazard span
            self._geom_of[bit] = g
            self.prog.append(ins("SEND2" if kind == "send" else "RECV2", q, off, nr, nc, stride, ut, nf * 65536 + fs if nf > 1 else 0))
        else: self.prog.append(ins({"send": "SEND", "recv": "RECV", "recvadd": "RECVADD"}[kind], q, off, words, ut))

    def post_sync(self, q: int, off: int, words: int):
        """a blocking receive into [off, off+words): waits for an older async op on the queue and for every transfer
        touching the buffer, then the move itself completes before the next instruction (nothing stays outstanding)"""
        bit = qbit("recv", q)
        need = ([bit] if bit in self.out and self.out[bit][1] != "stream" else []) + self.conflicts(off, words, writes=True)
        g = VIEW_GEOM.get((off, words))
        if g and not view_is_1d(g):
            # the DSRs of a 4-D view are held only while the blocking move runs, so it may be the (MAX+1)-th 4-D object
            # in flight (three mem4d objects at once passed on the appliance, dsr_probe_3; four did not, dsr_probe_4)
            live4 = [b for b, (ut_, k_, o_, w_, rt_) in self.out.items() if (o_, w_) in self._view4]
            if len(live4) > MAX_VIEW4D_INFLIGHT: need += live4
        self.wait(need)
        if g:
            nr, nc, stride, nf, fs = g
            self.prog.append(ins("RECV2S", q, off, nr, nc, stride, 0, nf * 65536 + fs if nf > 1 else 0))
        else: self.prog.append(ins("RECVS", q, off, words, 0))

    def post_sync_send(self, q: int, off: int, words: int):
        """blocking send of [off, off+words) on output queue q: waits for an older op on the queue and for every
        transfer writing the buffer, then completes before the next instruction"""
        bit = qbit("send", q)
        need = ([bit] if bit in self.out else []) + self.conflicts(off, words, writes=False)
        self.wait(need)
        g = VIEW_GEOM.get((off, words))
        if g:
            nr, nc, stride, nf, fs = g
            self.prog.append(ins("SEND2S", q, off, nr, nc, stride, 0, nf * 65536 + fs if nf > 1 else 0))
        else: self.prog.append(ins("SENDS", q, off, words, 0))

    def post_sync_fused(self, kind: str, q: int, off: int, words: int, qout: int = None):
        """blocking fused receive: Y += stream (RECVADDS) or out stream = in stream + Y (ADDFWDS), the form of
        MeshGEMV's @faddh; nothing stays outstanding on the input queue, nor on the output queue of an add-forward"""
        bit = qbit("recv", q)
        need = [bit] if bit in self.out and self.out[bit][1] != "stream" else []
        if kind == "addfwd":
            ob = qbit("send", qout)
            if ob in self.out: need.append(ob)
        need += self.conflicts(off, words, writes=(kind == "recvadd"))
        self.wait(need)
        self.prog.append(ins("RECVADDS", q, off, words, 0) if kind == "recvadd" else ins("ADDFWDS", q, qout, off, words, 0))

    def reserve(self, q: int):
        """hold input queue q for a stream that a later tile kernel reads synchronously (no runtime bit)"""
        bit = qbit("recv", q)
        if bit in self.out: self.wait([bit])
        self.out[bit] = (None, "stream", -1, 0, False)

    def release(self, q: int):
        self.out.pop(qbit("recv", q), None)

    def reserved_queues(self):
        return {QBASE + b for b, (ut, kind, off, w, rt) in self.out.items() if kind == "stream"}

    def before_compute(self, reads, writes):
        """reads/writes: lists of (off, words) the compute touches"""
        need = []
        for off, w in reads: need += self.conflicts(off, w, writes=False)
        for off, w in writes: need += self.conflicts(off, w, writes=True)
        self.wait(need)


class QueueMap:
    """per PE: receive color -> input queue index, send color -> output queue index.  With
    `dynamic` the input queues are a small pool rebound at runtime (REBIND): in_q returns the
    queue and whether a rebind is needed; `initial` records the comptime binding."""
    def __init__(self, dynamic=False):
        self.iq: Dict[int, int] = {}; self.oq: Dict[int, int] = {}
        self.dynamic = dynamic; self.bound: Dict[int, int] = {}; self.initial: Dict[int, int] = {}; self.rr = 0

    def in_q_dyn(self, cid, reserved=()):
        """returns (queue, needs_rebind); never rebinds a queue in `reserved` (a stream waiting to be consumed)"""
        for q, c in self.bound.items():
            if c == cid: return q, False
        if len(self.bound) < MAX_Q:
            q = QBASE + len(self.bound); self.bound[q] = cid; self.initial[q] = cid; return q, False
        for _ in range(MAX_Q):
            q = QBASE + (self.rr % MAX_Q); self.rr += 1
            if q not in reserved: break
        else: raise RuntimeError("every input queue is reserved by a pending stream")
        self.bound[q] = cid; return q, True

    def in_q(self, cid):
        if cid not in self.iq:
            assert len(self.iq) < MAX_Q, f"more than {MAX_Q} receive colors on one PE"
            self.iq[cid] = QBASE + len(self.iq)
        return self.iq[cid]

    def out_q(self, cid):
        if cid not in self.oq:
            assert len(self.oq) < MAX_Q, f"more than {MAX_Q} send colors on one PE"
            self.oq[cid] = QBASE + len(self.oq)
        return self.oq[cid]


# ----------------------------------------------------------------------------- 3D (local layers)
def program_3d(ex, color_of: Dict[str, int]) -> Tuple[Dict, Dict, Dict]:
    bm, kl, bn = ex.tile
    c_r, c_c = ex.point.params["c_r"], ex.point.params["c_c"]
    tables, stores, qmaps = {}, {}, {}
    for pe, (lr, lc) in ex.layer_of.items():
        st = Store(); prog = []; qm = QueueMap()
        A = st.get("A", bm * kl); B = st.get("B", kl * bn); C = st.get("C", bm * bn)
        prog.append(ins("GEMM", C, A, B, bm, kl, bn))
        base, region = C, bm * bn
        for ph in ex.phases:
            if not ph.streams:
                continue
            nparts = c_c if ph.name.endswith("row") else c_r
            me = lc if ph.name.endswith("row") else lr
            chunk = region // nparts
            for stp in ph.steps.get(pe, []):
                recvs = [(qm.in_q(color_of[stream]), st.get(f"R{ph.name}{int(buf[1:])}", words), words) for stream, words, buf in stp.recvs]
                sends = [(qm.out_q(color_of[stream]), base + int(buf[1:]) * chunk, words) for stream, direction, words, buf in stp.sends]
                emit_rounds(prog, sends, recvs)
                for stream, words, buf in stp.recvs:
                    q = int(buf[1:]); r = st.get(f"R{ph.name}{q}", words)
                    prog.append(ins("ADD", base + q * chunk, r, words))
            base, region = base + me * chunk, chunk
        st.map["Cown"] = (base, region)
        if rep is not None:
            prog.append(ins("LOOPEND", rep[1])); prog.append(ins("WAIT"))    # jump back happens at a segment end
        prog.append(ins("END"))
        tables[pe] = prog; stores[pe] = st.off; STORE_MAPS[pe] = dict(st.map); qmaps[pe] = qm
    return tables, stores, qmaps


# ----------------------------------------------------------------------------- dataflow kernels
def inv_oq_cid(qm, q):
    """colour bound to output queue q (ring protocol: the matching input queue must be drained before sourcing)"""
    for cid, qq in qm.oq.items():
        if qq == q: return cid
    return None


def in_q_of(qm, cid):
    """input queue currently holding colour cid on this PE (static map or the dynamic pool's current binding)"""
    if cid is None: return None
    if qm.dynamic:
        return next((q for q, c in qm.bound.items() if c == cid), None)
    return qm.iq.get(cid)


def program_df(exdf, color_of: Dict[str, int], b: int, *, store_alignment=1) -> Tuple[Dict, Dict, Dict]:
    tables, stores, qmaps = {}, {}, {}
    pes = sorted({pe for subs in exdf.steps for sub in subs for pe in sub} | {exdf.sched.home(blk) for blk in exdf.sched.initial}
                 | {(y, x) for y in range(exdf.sched.h) for x in range(exdf.sched.w)})     # idle PEs get an END-only program
    words = b * b
    S_ = exdf.sched
    def wof(bname):          # words of a named block (per-block sizes for GEMV; b*b otherwise)
        f = getattr(S_, "block_words", None)
        if not f: return words
        parts = bname.split("_"); return f(tuple([parts[0]] + [int(t) for t in parts[1:]]))
    dynamic = getattr(exdf, "dynamic_queues", getattr(exdf, "mode", "relay") == "multicast")
    switched = getattr(exdf, "mode", "relay") in ("switched", "ring")
    ring = getattr(exdf, "mode", "relay") == "ring"
    for pe in pes:
        st = Store(alignment=store_alignment); prog = []; qm = QueueMap(dynamic=dynamic)
        bundles = getattr(S_, "bundles", ())          # field bundles (stencil_eq): members of one bundle lie consecutively
        mate = {m: tuple(b) for b in bundles for m in b}
        placed = set()
        for blk in sorted(exdf.sched.initial):
            if exdf.sched.home(blk) != pe or blk in placed: continue
            group = [(m,) + tuple(blk[1:]) for m in mate[blk[0]]] if blk[0] in mate else [blk]
            for b_ in group:
                st.get("_".join(map(str, b_)), S_.words_of(b_)); placed.add(b_)
        rep = getattr(S_, "repeat", None)
        trk = AsyncTracker(prog) if OVERLAP else None
        items = [(si, pst) for si, subs in enumerate(exdf.steps) for sub in subs for pst in [sub.get(pe)] if pst is not None]
        body_idx = next((k for k, (si, _) in enumerate(items) if rep is not None and si >= exdf.body_start_sub), None)

        def slot(buf, w_, send):
            """store offset of a transfer buffer; a VIEW block (dataflow.view_name) is a rectangle of this PE's own
            base block: a send reads rows r0.. cols c0.. of it, a receive lands into rows r1.. cols c1.."""
            v = DF.parse_view(buf.split("_")[0]) if "@" in buf else None
            if not v: return st.get(buf, w_)
            base, r0, nr, c0, nc, r1, c1 = v; nf, fs = DF.view_frames(buf.split("_")[0])
            R, C = S_.shapes[base]
            fo = st.get(f"{base}_{pe[0]}_{pe[1]}", R * C)
            if nf > 1: assert fs == R * C, f"bundle view {buf}: frame stride {fs} != {R * C}"
            off = fo + ((r0 * C + c0) if send else (r1 * C + c1))
            VIEW_GEOM[(off, nr * nc * nf)] = (nr, nc, C, nf, fs)
            return off
        def resolve(pst):
            """queue / store resolution of a sub-step's transfers, in program order"""
            rv = []
            for name, w_, buf in pst.recvs:
                if dynamic:
                    q, rebind = qm.in_q_dyn(color_of[name]); rv.append((q, slot(buf, w_, False), w_, color_of[name] if rebind else None))
                else:
                    rv.append((qm.in_q(color_of[name]), slot(buf, w_, False), w_, None))
            # ("_echo" / "_scratch" are plain slots in the store map, allocated above)
            sv = [(qm.out_q(color_of[name]), slot(buf, w_, True), w_) for name, direction, w_, buf in pst.sends]
            fused = []
            rsv = trk.reserved_queues() if trk else set()
            for name, w_, ybuf in getattr(pst, "recvadds", []):
                q, rebind = (qm.in_q_dyn(color_of[name], rsv) if dynamic else (qm.in_q(color_of[name]), False))
                fused.append(("recvadd", q, None, st.get(ybuf, w_), w_, color_of[name] if rebind else None))
            for name, oname, direction, w_, ybuf in getattr(pst, "addfwds", []):
                q, rebind = (qm.in_q_dyn(color_of[name], rsv) if dynamic else (qm.in_q(color_of[name]), False))
                fused.append(("addfwd", q, qm.out_q(color_of[oname]), st.get(ybuf, w_), w_, color_of[name] if rebind else None))
            for name, w_, bname in getattr(pst, "recvstreams", []):
                q, rebind = (qm.in_q_dyn(color_of[name], rsv) if dynamic else (qm.in_q(color_of[name]), False))
                fused.append(("stream", q, None, bname, w_, color_of[name] if rebind else None))
            # receives of one queue are posted in the senders' order (PEStep.rx_order), whatever their kind
            order = getattr(pst, "rx_order", [])
            if order:
                pos = {nm: i for i, nm in enumerate(order)}
                names_f = [x[0] for x in getattr(pst, "recvadds", [])] + [x[0] for x in getattr(pst, "addfwds", [])] + [x[0] for x in getattr(pst, "recvstreams", [])]
                names_r = [x[0] for x in pst.recvs]
                fused = [f_ for _, f_ in sorted(zip(names_f, fused), key=lambda z: pos.get(z[0], 1 << 30))]
                rv = [r_ for _, r_ in sorted(zip(names_r, rv), key=lambda z: pos.get(z[0], 1 << 30))]
            return sv, rv, fused

        def compute_bufs(pst):
            """(buffers read, buffers written) by the computes of a sub-step, as (off, words)"""
            rd = [st.get(x, wof(x)) for name, args in pst.compute for x in args["in"]]
            wr = [st.get(x, wof(x)) for name, args in pst.compute for x in args["out"]]
            f = lambda offs: [(o, st_words(o)) for o in offs]
            return f(rd), f(wr)
        inv = {}
        def st_words(off):
            if len(inv) != len(st.map): inv.update({o: w_ for o, w_ in st.map.values()})
            return inv[off]

        resolved = {}                                            # item index -> (sends, recvs, fused)
        stream_q = {}                                            # block name -> input queue holding its stream
        posted = {}                                              # item index -> Counter of (kind, q, off) already posted (hoisted)
        # (a COUNTER, not a set: two drains of one sub-step share the queue AND the scratch offset, so identical keys
        #  occur legitimately; a set dropped the second receive -- the multicast-lowering wrong results of 2026-11-26)
        from collections import Counter
        # SYNC_TAIL_SEND: the index after which this PE receives nothing more (no landing, fused or stream receive)
        def _has_rx(pst): return bool(pst.recvs or getattr(pst, "recvadds", None) or getattr(pst, "addfwds", None) or getattr(pst, "recvstreams", None))
        last_rx = max([i for i, (_, p_) in enumerate(items) if _has_rx(p_)], default=-1)
        def buffered(off, w_):
            g_ = VIEW_GEOM.get((off, w_))
            return SEND_BUF_WORDS > 0 and (view_words(g_) if g_ else w_) <= SEND_BUF_WORDS
        for idx, (si, pst) in enumerate(items):
            if body_idx is not None and idx == body_idx:
                if trk: trk.wait_all()
                prog.append(ins("WAIT")); prog.append(ins("LOOPSTART"))      # a segment boundary, then the marker
            if idx not in resolved: resolved[idx] = resolve(pst)
            sends, recvs, fused = resolved[idx]; done_ = posted.get(idx, Counter())
            if not trk and fused:
                raise ValueError("streaming fusion needs the overlap carrier (emit_interp.OVERLAP) or stream_fuse.ENABLED = False")
            if trk:
                # overlap: post every transfer of the sub-step (sends first, FIFO order per queue), each with only the
                # waits its own hazards require; no WAIT-all.  BATCH_WAIT: those waits are taken together, once, first.
                if BATCH_WAIT and not ring:
                    plan = [("send", q, off, w_, None) for q, off, w_ in sends if done_[("send", q, off)] == 0]
                    plan += [(kind, q, off, w_, qo) for kind, q, qo, off, w_, rb in fused if kind != "stream"]
                    plan += [("recv", q, off, w_, None) for q, off, w_, rb in recvs if done_[("recv", q, off)] == 0]
                    if plan: trk.prewait(plan)
                for q, off, w_ in sends:
                    if done_[("send", q, off)] > 0: done_[("send", q, off)] -= 1
                    else:
                        if ring:
                            # ring protocol: a PE sources on a colour only after its previous receive on that colour (even a
                            # drain) completed -- its router must have passed the previous stream's ADV before new data
                            cid_ = inv_oq_cid(qm, q); qi = in_q_of(qm, cid_)
                            if qi is not None and qbit("recv", qi) in trk.out: trk.wait([qbit("recv", qi)])
                        if not ring and not switched and ((SYNC_TAIL_SEND and body_idx is None and idx > last_rx and not VIEW_GEOM.get((off, w_))) or buffered(off, w_)):
                            trk.post_sync_send(q, off, w_)
                        else: trk.post("send", q, off, w_)
                # streaming ops and landing receives after the sends, in the senders' order (PEStep.rx_order) so that
                # two transfers of one queue are consumed in the order they were posted
                order = getattr(pst, "rx_order", [])
                if order:
                    pos = {nm: i for i, nm in enumerate(order)}
                    nf = [x[0] for x in getattr(pst, "recvadds", [])] + [x[0] for x in getattr(pst, "addfwds", [])] + [x[0] for x in getattr(pst, "recvstreams", [])]
                    nr = [x[0] for x in pst.recvs]
                    seq = sorted([(pos.get(n_, 1 << 30), 0, i, "fused") for i, n_ in enumerate(sorted(nf, key=lambda n_: pos.get(n_, 1 << 30)))] +
                                 [(pos.get(n_, 1 << 30), 1, i, "recv") for i, n_ in enumerate(sorted(nr, key=lambda n_: pos.get(n_, 1 << 30)))])
                else:
                    seq = [(0, 0, i, "fused") for i in range(len(fused))] + [(1, 1, i, "recv") for i in range(len(recvs))]
                for _, _, i, kind_ in seq:
                    if kind_ == "fused":
                        kind, q, qo, off, w_, rb = fused[i]
                        if rb is not None:
                            trk.wait([qbit("recv", q)]); prog.append(ins("REBIND", q, rb))
                        if kind == "stream": trk.reserve(q); stream_q[off] = q      # off = block name here
                        elif SYNC_RECV and SYNC_FUSED and not ring and kind in ("recvadd", "addfwd"): trk.post_sync_fused(kind, q, off, w_, qout=qo)
                        else: trk.post(kind, q, off, w_, qout=qo)
                    else:
                        q, off, w_, rb = recvs[i]
                        if done_[("recv", q, off)] > 0: done_[("recv", q, off)] -= 1; continue
                        if rb is not None:
                            trk.wait([qbit("recv", q)])              # the queue must be drained before rebinding
                            prog.append(ins("REBIND", q, rb))
                        if SYNC_RECV and not ring: trk.post_sync(q, off, w_)
                        else: trk.post("recv", q, off, w_)
            else:
                for q, off, w_, rb in recvs:
                    if rb is not None: prog.append(ins("REBIND", q, rb))
                if recvs or sends:
                    emit_rounds(prog, sends, [(q, off, w_) for q, off, w_, rb in recvs])
            if switched and pst.sends:
                for q in sorted({qm.out_q(color_of[name]) for name, *_ in pst.sends}):
                    if trk: trk.wait([qbit("send", q)])              # the data must be out before the control wavelet
                    prog.append(ins("CTRL", q))              # close every stream this PE sourced in the step
            # lookahead 1: post the NEXT sub-step's transfers before this sub-step's computes when that costs no wait --
            # queue idle, microthread free, no outstanding transfer on the buffer, and the buffer untouched by these
            # computes (a send only needs the buffer not written; a receive needs it neither read nor written).
            # Same-queue FIFO order is kept: once a transfer of the next sub-step stays behind, so do the later ones
            # on its queue.  Not across a loop boundary; a receive that needs a queue rebind stays in place.
            if trk and HOIST and idx + 1 < len(items) and not (body_idx is not None and idx + 1 == body_idx):
                nsends, nrecvs, _nf = resolved.setdefault(idx + 1, resolve(items[idx + 1][1]))
                rd, wr = compute_bufs(pst); got = posted.setdefault(idx + 1, Counter()); held = set()
                ovl = lambda off, w_, lst: any(trk._ovl(off, w_, o, ww) for o, ww in lst)
                for q, off, w_ in nsends:
                    bit = qbit("send", q)
                    if not ring and not switched and buffered(off, w_): held.add(q); continue       # blocking, in its own place
                    if q in held or bit in trk.out or not trk.free or trk.conflicts(off, w_, writes=False) or ovl(off, w_, wr):
                        held.add(q); continue
                    if ring:
                        cid_ = inv_oq_cid(qm, q); qi = in_q_of(qm, cid_)
                        if qi is not None and qbit("recv", qi) in trk.out: held.add(q); continue
                    trk.post("send", q, off, w_); got[("send", q, off)] += 1
                for q, off, w_, rb in nrecvs:
                    bit = qbit("recv", q)
                    if SYNC_RECV and not ring: break                 # receives are blocking moves in their own sub-step
                    if rb is not None or q in held or bit in trk.out or not trk.free or trk.conflicts(off, w_, writes=True) or ovl(off, w_, rd + wr):
                        held.add(q); continue
                    trk.post("recv", q, off, w_); got[("recv", q, off)] += 1
            for name, args in pst.compute:
                mark = len(prog)                             # (overlap) the compute's instruction is emitted, then the
                # WAITM for the transfers touching its buffers is inserted in front of it
                if hasattr(S_, "tile_key") and S_.tile_key(name, pe, [_blk(x) for x in args["in"]], [_blk(x) for x in args["out"]]) is not None:
                    blks = list(args["out"]) + [x for x in args["in"] if x not in args["out"]]     # (op 26) tilegen instance
                    inst = S_.tile_of[S_.tile_key(name, pe, [_blk(x) for x in args["in"]], [_blk(x) for x in args["out"]])]
                    tid = list(S_.tiles).index(inst); K_ = S_.tiles[inst]
                    strm = args.get("streams", {})
                    assert all((x in strm) == (arr in getattr(K_, "streams", {})) for x, arr in zip(blks, K_.args())), f"stream arguments of {inst} do not match the lowering: {strm}"
                    vals = [stream_q[x] if x in strm else st.get(x, wof(x)) for x in blks]       # a stream argument = its queue
                    assert len(vals) <= 6, "TILE takes at most 6 array arguments"
                    prog.append(ins("TILE", tid, *vals))
                    for x in strm: trk.release(stream_q.pop(x))                              # consumed synchronously
                elif name in ("trsm", "trsmrt"):
                    L, Bb = args["in"]; X = args["out"][0]
                    prog.append(ins("TRSM" if name == "trsm" else "TRSMRT", st.get(X, words), st.get(L, words), st.get(Bb, words), b))
                elif name == "chol":
                    A = args["in"][0]; L = args["out"][0]
                    prog.append(ins("CHOL", st.get(L, words), st.get(A, words), b))
                elif name == "add":
                    dst, src = args["in"]
                    prog.append(ins("ADD", st.get(dst, wof(dst)), st.get(src, wof(src)), wof(dst)))
                elif name == "matvec":              # y[NT] += x[MT] . W[MT x NT]   (op 14)
                    x_, Wb = args["in"][:2]; y = args["out"][0]
                    prog.append(ins("MATVEC", st.get(y, wof(y)), st.get(x_, wof(x_)), st.get(Wb, wof(Wb))))
                elif name == "pivot":               # rank-1 Cholesky: diagonal step (op 15)
                    T = args["in"][0]; lseg, piv = args["out"]; jl = int(lseg.split("_")[1]) % S_.rank1
                    prog.append(ins("PIVOT", st.get(T, wof(T)), st.get(lseg, wof(lseg)), st.get(piv, wof(piv)), jl))
                elif name == "scale":               # (op 16)
                    T, piv = args["in"]; lseg = args["out"][0]; jl = int(lseg.split("_")[1]) % S_.rank1
                    prog.append(ins("SCALE", st.get(T, wof(T)), st.get(piv, wof(piv)), st.get(lseg, wof(lseg)), jl))
                elif name == "ger":                 # (op 17)
                    T, lr, lc = args["in"]
                    prog.append(ins("GER", st.get(T, wof(T)), st.get(lr, wof(lr)), st.get(lc, wof(lc))))
                elif name == "halo":                # (op 18) strips the PE sends
                    u = args["in"][0]; n_, s_, w_, e_ = args["out"]
                    prog.append(ins("HALO", st.get(u, wof(u)), st.get(n_, wof(n_)), st.get(s_, wof(s_)), st.get(w_, wof(w_)), st.get(e_, wof(e_))))
                elif name == "stencil":             # (op 19) u <- 1/4 sum of neighbours
                    u, tmp, n_, s_, w_, e_ = args["in"]
                    prog.append(ins("STENCIL", st.get(u, wof(u)), st.get(tmp, wof(tmp)), st.get(n_, wof(n_)), st.get(s_, wof(s_)), st.get(w_, wof(w_)), st.get(e_, wof(e_))))
                elif name == "halo_ew":             # (op 23)
                    u = args["in"][0]; wl, er = args["out"]
                    prog.append(ins("HALO_EW", st.get(u, wof(u)), st.get(wl, wof(wl)), st.get(er, wof(er))))
                elif name == "halo_ns":             # (op 24)
                    u, w_, e_ = args["in"]; nx, sx = args["out"]
                    prog.append(ins("HALO_NS", st.get(u, wof(u)), st.get(nx, wof(nx)), st.get(sx, wof(sx)), st.get(w_, wof(w_)), st.get(e_, wof(e_))))
                elif name == "stencil9":            # (op 25)
                    u, tmp, nx, sx, w_, e_ = args["in"]
                    prog.append(ins("STENCIL9", st.get(u, wof(u)), st.get(tmp, wof(tmp)), st.get(nx, wof(nx)), st.get(sx, wof(sx)), st.get(w_, wof(w_)), st.get(e_, wof(e_))))
                elif name in STMT_KERNEL_OF:        # (op 40) generated statement kernel (kernelgen.Spec): id, out, inputs, N
                    out_ = args["out"][0]; ins_ = [b_ for b_ in args["in"] if b_ != out_]
                    n_ = getattr(exdf.sched, "stmt_n_of", {}).get(_blk(out_), getattr(exdf.sched, "spmm_n", 1))
                    prog.append(ins("STMT", STMT_KERNEL_OF[name], st.get(out_, wof(out_)), *[st.get(b_, wof(b_)) for b_ in ins_][:3], *([0] * (3 - len(ins_))), n_))
                elif name.startswith("spmv_") or name.startswith("spmm_"):   # (op 30..37) P += A_tile(packed csr/coo/ell/dia) . x   (sparse.py)
                    A_, x_, P_ = args["in"]; fmt = name[5:]
                    opn = ("SPMV" if name.startswith("spmv") else "SPMM") + ("" if fmt == "csr" else "_" + fmt.upper())
                    prog.append(ins(opn, st.get(P_, wof(P_)), st.get(A_, wof(A_)), st.get(x_, wof(x_)), getattr(exdf.sched, "spmm_n", 1)))
                elif name == "transpose":           # (op 22)
                    A = args["in"][0]; At = args["out"][0]
                    prog.append(ins("TRANSPOSE", st.get(At, wof(At)), st.get(A, wof(A)), b))
                else:
                    L, X, Cc = args["in"]
                    op = {"gemm_add": "GEMM", "gemm_sub": "GEMMN", "gemm_nt": "GEMMNT"}.get(name) or ("GEMMNT" if exdf.sched.name.startswith("chol") else "GEMMN")
                    prog.append(ins(op, st.get(Cc, words), st.get(L, words), st.get(X, words), b, b, b))
                if trk:
                    emitted = prog[mark:]; del prog[mark:]
                    bufs = lambda names: [st.map[x] for x in names if x in st.map]
                    trk.before_compute(bufs(args["in"]), bufs(args["out"]))
                    prog.extend(emitted)
        if rep is not None:
            if trk: trk.wait_all()
            prog.append(ins("LOOPEND", rep[1])); prog.append(ins("WAIT"))    # jump back happens at a segment end
        if trk: trk.wait_all()                                                # nothing in flight when the clock stops
        prog.append(ins("END"))
        tables[pe] = prog; stores[pe] = st.off; STORE_MAPS[pe] = dict(st.map); qmaps[pe] = qm
    return tables, stores, qmaps


# ----------------------------------------------------------------------------- emission
def gemm_shapes(tables):
    """all (bm, bk, bn) used by GEMM-shaped ops (1, 10, 11) in the tables; the interpreter builds the
    mem4d views at comptime, so one shape per output is required."""
    return sorted({(row[4], row[5], row[6]) for t in tables.values() for row in t if row[0] in (1, 10, 11)})


def emit(h, w, f, tables: Dict, stores: Dict, qmaps: Dict, outdir: str, title: str, arch="wse3-sim-1.4", matvec_dims=None, dtype="f32", stencil_dims=None, transpose_b=None, tiles=None):
    """arch: 'wse3-sim-1.4' (fabric_color required on DSDs) or 'wse3-hw' (2026-05 stack: fabric_color deprecated,
    color comes from the queue binding)."""
    os.makedirs(outdir, exist_ok=True)
    switched = isinstance(f, F.SwitchFabric)
    # official dual-dialect idiom: the wse2/1.4.0-sim form carries .fabric_color, the wse3 hardware form does not;
    # we still emit two trees (the GEMM form differs by compiler version), but each DSD is written the official way
    fc = (lambda q, kind: f".fabric_color = {kind}{q}_color, ") if arch != "wse3-hw" else (lambda q, kind: "")
    # f16: two elements per 32-bit wavelet (simd_mode spelling is a dialect split), @mov16 moves.  (The f16 garbage of
    # 2026-11-10 was the reduce ADD still emitting @fadds on f16 DSDs -- fixed below as ADDOP -- not the simd packing.)
    T = dtype
    simd = (".simd_mode = .{ .simd_max = true }, " if arch == "wse3-hw" else ".simd_mode = .{ .simd_64 = true }, ") if dtype == "f16" else ""
    MOV = "@mov16" if dtype == "f16" else "@fmovs"
    ADDOP = "@faddh" if dtype == "f16" else "@fadds"
    shapes = gemm_shapes(tables)
    assert len(shapes) <= 1, f"interpreter needs one GEMM tile shape per output, got {shapes}"
    BM, BK, BN = shapes[0] if shapes else (1, 1, 1)
    MT, NT = matvec_dims or (1, 1)
    try:                                                        # self-contained instruction-level check (check_package.py)
        import fabsim as _fs
        _tbl = _fs.route_table(f)
        json.dump({f"{pe[0]},{pe[1]},{cid}": [sorted(rx), sorted(tx)] for (pe, cid), (rx, tx) in _tbl.items()}, open(f"{outdir}/routes.json", "w"))
    except Exception: pass
    if switched:                                                # switch positions per (PE, colour): check_package replays the ring
        json.dump({f"{pe[0]},{pe[1]},{c.cid}": [[sorted(rx), sorted(tx)] for rx, tx in pos] for c in f.colors for pe, pos in c.positions.items()},
                  open(f"{outdir}/positions.json", "w"))
    ncolors = len(f.colors)
    if not switched:
        assert all(len(c.positions) == 1 for c in f.colors), "interpreter emitter: no switch positions"
    maxlen = max(len(t) for t in tables.values())
    maxstore = max(stores.values())
    QS = list(range(QBASE, QBASE + MAX_Q))
    L = [f"// generated ({arch}): {title}", f"const width: i16 = {w};", f"const height: i16 = {h};", f"const PROG_LEN: i16 = {maxlen};"]
    for cid in range(max(ncolors, 1)):      # a single-PE package has no colours but the queue params still name c0 (batch 2 emitter bug #2)
        L.append(f"const c{cid}: color = @get_color({cid});")
    L.append('const memcpy = @import_module("<memcpy/get_params>", .{ .width = width, .height = height });')
    for y in range(h):
        for x in range(w):
            prog = tables.get((y, x), [ins("END")])
            padded = prog + [ins("END")] * (maxlen - len(prog))
            flat = ", ".join(str(v) for row in padded for v in row)
            L.append(f"const PROG_{y}_{x} = [{maxlen * 8}]i16 {{ {flat} }};")
    L.append("layout {")
    L.append("  @set_rectangle(width, height);")
    for y in range(h):
        for x in range(w):
            qm = qmaps.get((y, x), QueueMap())
            inv_iq = dict(qm.initial) if qm.dynamic else {q: cid for cid, q in qm.iq.items()}
            inv_oq = {q: cid for cid, q in qm.oq.items()}
            # an unused queue must NOT be initialized (it would steal the wavelets of a duplicated color):
            # used flags tell the PE program which queues to bind
            qargs = ", ".join([f".in{q}_color = c{inv_iq.get(q, 0)}, .in{q}_used = {'true' if q in inv_iq else 'false'}" for q in QS] +
                              [f".out{q}_color = c{inv_oq.get(q, 0)}, .out{q}_used = {'true' if q in inv_oq else 'false'}" for q in QS])
            L.append(f'  @set_tile_code({x}, {y}, "pe.csl", .{{ .memcpy_params = memcpy.get_params({x}), .store_words = {maxstore}, .prog = PROG_{y}_{x}, {qargs} }});')
            for c in f.colors:
                if switched:
                    pos = c.positions.get((y, x))
                    if not pos:
                        continue
                    def fmt(r, base):
                        rx, tx = r
                        rxs = ", ".join(DIRS[d] for d in sorted(rx)); txs = ", ".join(DIRS[d] for d in sorted(tx))
                        return f".{{ .rx = .{{{rxs}}}, .tx = .{{{txs}}} }}" if base else f".{{ .rx = {rxs}, .tx = .{{{txs}}} }}"
                    sw = ", ".join(f".pos{k} = {fmt(r, False)}" for k, r in enumerate(pos[1:], 1))
                    line = f"  @set_color_config({x}, {y}, c{c.cid}, .{{ .routes = {fmt(pos[0], True)}" + (f", .switches = .{{ {sw}, .pop_mode = .{{ .pop_on_advance = true }} }}" if sw else "") + " });"
                    L.append(line)
                    continue
                r = c.positions[0].get((y, x))
                if r is None:
                    continue
                rx, tx = r
                L.append(f"  @set_color_config({x}, {y}, c{c.cid}, .{{ .routes = .{{ .rx = .{{{', '.join(DIRS[d] for d in sorted(rx))}}}, .tx = .{{{', '.join(DIRS[d] for d in sorted(tx))}}} }} }});")
    L.append(f'  @export_name("store", [*]{T}, true);')
    L.append('  @export_name("tsc", [*]u32, true);')
    L.append('  @export_name("f_run", fn()void);')
    L.append("}")
    open(os.path.join(outdir, "layout.csl"), "w").write("\n".join(L) + "\n")
    q_params = " ".join([f"param in{q}_color: color; param in{q}_used: bool;" for q in QS] + [f"param out{q}_color: color; param out{q}_used: bool;" for q in QS])
    q_decl = "\n".join([f"const iq{q} = @get_input_queue({q});" for q in QS] + [f"const oq{q} = @get_output_queue({q});" for q in QS])
    # hoisted fabric base DSDs (extent must be comptime: 1, lengthened at the call site)
    fab_decl = "\n".join([f"var fin{q} = @get_dsd(fabin_dsd, .{{ .extent = 1, {simd}{fc(q, 'in')}.input_queue = iq{q} }});" for q in QS] +
                          [f"var fout{q} = @get_dsd(fabout_dsd, .{{ .extent = 1, {simd}{fc(q, 'out')}.output_queue = oq{q} }});" for q in QS])
    q_init = "\n".join([f"    if (in{q}_used) {{ @initialize_queue(iq{q}, .{{ .color = in{q}_color }}); }}" for q in QS] +
                        [f"    if (out{q}_used) {{ @initialize_queue(oq{q}, .{{ .color = out{q}_color }}); }}" for q in QS])
    # one completion task per queue; each sets its own bit in done_m (bits 0..3 = in queues, 4..7 = out queues)
    # local task IDs: 8..20 are free on both the 1.4.0 simulator and the 2026-05 hardware stack
    # (21-23 and 27-30 are reserved by memcpy; 24-26 disputed) -> step=8, din 9..14, dout 15..20
    assert MAX_Q <= 6
    done_tasks = "\n".join([f"const din{q}_id: local_task_id = @get_local_task_id({9 + i});\ntask din{q}() void {{ done_m |= {1 << i}; @activate(step_id); }}" for i, q in enumerate(QS)] +
                            [f"const dout{q}_id: local_task_id = @get_local_task_id({9 + MAX_Q + i});\ntask dout{q}() void {{ done_m |= {1 << (MAX_Q + i)}; @activate(step_id); }}" for i, q in enumerate(QS)])
    bind_tasks = "\n".join([f"    @bind_local_task(din{q}, din{q}_id);" for q in QS] + [f"    @bind_local_task(dout{q}, dout{q}_id);" for q in QS])
    geoms = sorted({(int(r[3]), int(r[4]), int(r[5])) for prog in tables.values() for r in prog if r[0] in (38, 39, 42) and not r[7]})
    geoms3 = sorted({(int(r[7]) // 65536, int(r[3]), int(r[4]), int(r[7]) % 65536, int(r[5])) for prog in tables.values() for r in prog if r[0] in (38, 39, 42) and r[7]})
    # view DSDs (batch5, 2026-12-01): a one-row view (1 x nc) is a contiguous vector and a one-column view (nr x 1) a
    # strided vector, so both are mem1d_dsd (one DSR each); only a true rectangle needs mem4d_dsd, which the hardware
    # backend charges about four DSRs (the SS<=16 failures of the stencil halos, four 4-D views in flight at once)
    is1d = lambda nr, nc: VIEW_1D and (nr == 1 or nc == 1)
    def _view_decl(nr, nc, st_):
        if is1d(nr, nc): return f"var view_{nr}x{nc}_s{st_} = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{nr * nc}}} -> store[i * {st_ if nc == 1 else 1}] }});"
        return f"var view_{nr}x{nc}_s{st_} = @get_dsd(mem4d_dsd, .{{ .tensor_access = |r, c|{{{nr}, {nc}}} -> store[r * {st_} + c] }});"
    def _view_decl3(nf, nr, nc, fs, st_):
        """a bundle view: nf frames fs words apart, the same rectangle in each; one mem4d_dsd of 2 or 3 dimensions"""
        nm = f"view_{nf}x{nr}x{nc}_s{fs}_{st_}"
        if nr == 1: return f"var {nm} = @get_dsd(mem4d_dsd, .{{ .tensor_access = |f, c|{{{nf}, {nc}}} -> store[f * {fs} + c] }});"
        if nc == 1: return f"var {nm} = @get_dsd(mem4d_dsd, .{{ .tensor_access = |f, r|{{{nf}, {nr}}} -> store[f * {fs} + r * {st_}] }});"
        return f"var {nm} = @get_dsd(mem4d_dsd, .{{ .tensor_access = |f, r, c|{{{nf}, {nr}, {nc}}} -> store[f * {fs} + r * {st_} + c] }});"
    VIEW_DSDS = "\n".join([_view_decl(nr, nc, st_) for nr, nc, st_ in geoms] + [_view_decl3(*g_) for g_ in geoms3])
    geoms4 = [g_ for g_ in geoms if not is1d(*g_[:2])]; geoms1 = [g_ for g_ in geoms if is1d(*g_[:2])]
    for fn_, gs, ty in (("view_dsd", geoms4, "mem4d_dsd"), ("view_dsd1", geoms1, "mem1d_dsd")):
        if not gs: continue
        VIEW_DSDS += f"\nfn {fn_}(off: i16, nr: i16, nc: i16, stride: i16) {ty} {{\n    var d = view_" + f"{gs[0][0]}x{gs[0][1]}_s{gs[0][2]}" + ";\n"
        for nr, nc, st_ in gs: VIEW_DSDS += f"    if (nr == {nr} and nc == {nc} and stride == {st_}) {{ d = view_{nr}x{nc}_s{st_}; }}\n"
        VIEW_DSDS += "    return @increment_dsd_offset(d, off, " + T + ");\n}"
    UTS = range(2, 8)
    def ut_switch(body):      # the DSD op-setting struct must be comptime: one literal branch per microthread
        return "switch (u) { " + " ".join(f"{t} => {{ {body(t)} }}," for t in UTS) + " else => {} }"
    recv_cases = "\n".join(f"        {q} => {{ posted |= {1 << i}; " + ut_switch(lambda t, q=q: f"{MOV}(dst, @set_dsd_length(fin{q}, @as(u16, words)), .{{ .async = true, .ut_id = @get_ut_id({t}), .activate = din{q}_id }});") + " }," for i, q in enumerate(QS))
    send_cases = "\n".join(f"        {q} => {{ posted |= {1 << (MAX_Q + i)}; " + ut_switch(lambda t, q=q: f"{MOV}(@set_dsd_length(fout{q}, @as(u16, words)), src, .{{ .async = true, .ut_id = @get_ut_id({t}), .activate = dout{q}_id }});") + " }," for i, q in enumerate(QS))
    # streaming forms: the DSD op reads the input queue directly (no landing); completion = the input queue's task
    recvadd_cases = "\n".join(f"        {q} => {{ posted |= {1 << i}; " + ut_switch(lambda t, q=q: f"{ADDOP}(dst, dst, @set_dsd_length(fin{q}, @as(u16, words)), .{{ .async = true, .ut_id = @get_ut_id({t}), .activate = din{q}_id }});") + " }," for i, q in enumerate(QS))
    addfwd_cases = "\n".join(f"        {qi * 16 + qo} => {{ posted |= {1 << i}; " + ut_switch(lambda t, qi=qi, qo=qo: f"{ADDOP}(@set_dsd_length(fout{qo}, @as(u16, words)), @set_dsd_length(fin{qi}, @as(u16, words)), src, .{{ .async = true, .ut_id = @get_ut_id({t}), .activate = din{qi}_id }});") + " }," for i, qi in enumerate(QS) for qo in QS)
    # control wavelets only in switched outputs (the encoding is the least certain line of the dialect)
    if switched:
        ctrl_decl = "\n".join(f"var fctl{q} = @get_dsd(fabout_dsd, .{{ .extent = 1, {fc(q, 'out')}.output_queue = oq{q}, .control = true }});" for q in QS)
        ctrl_cases = "\n".join(f"        {q} => {{ @mov32(fctl{q}, ADV_WAVELET); }}," for q in QS)
        ctrl_import = ('const ctrl = @import_module("<control>");\n'
                       '// SWITCH_ADV encoding exactly as SpaDA emits it (compiles on 1.4.0): adjust if the installed control.csl differs\n'
                       'const ADV_WAVELET: u32 = ctrl.encode_single_payload(ctrl.opcode.SWITCH_ADV, true, {}, 0);')
    else:
        ctrl_decl = ""; ctrl_cases = ""; ctrl_import = ""
    op7_case = ("            7 => { switch (a1) {\n" + ctrl_cases + "\n                       else => {},\n                   } },") if switched else "            7 => {},"
    import localgen
    KERNELS, kernel_forms = localgen.kernel_library(BM, BK, BN, arch, matvec_dims=(MT, NT), dtype=dtype, stencil_dims=stencil_dims, transpose_b=transpose_b, tiles=tiles, stmt_kernels=STMT_KERNELS)
    # batch4 emitter bug 2: dispatch only the kernel opcodes the program contains, and keep only the library functions
    # those cases reach (localgen.prune_library); unused file-scope DSDs go with them and return their DSRs
    KERNEL_DISPATCH = [(1, "gemm_add(a1, a2, a3)"), (10, "gemm_sub(a1, a2, a3)"), (11, "gemmnt(a1, a2, a3)"), (2, "trsm(a1, a2, a3)"),
                       (12, "trsmrt(a1, a2, a3)"), (3, "chol(a1, a2)"), (14, "matvec(a1, a2, a3)"), (15, "pivot(a1, a2, a3, a4)"),
                       (16, "scale(a1, a2, a3, a4)"), (17, "ger(a1, a2, a3)"), (18, "halo(a1, a2, a3, a4, a5)"),
                       (19, "stencil(a1, a2, a3, a4, a5, a6)"), (22, "transpose(a1, a2)"), (23, "halo_ew(a1, a2, a3)"),
                       (24, "halo_ns(a1, a2, a3, a4, a5)"), (25, "stencil9(a1, a2, a3, a4, a5, a6)"),
                       (26, "tile_dispatch(a1, a2, a3, a4, a5, a6, a7)"), (30, "spmv_csr(a1, a2, a3)"), (31, "spmm_csr(a1, a2, a3, a4)"),
                       (32, "spmv_coo(a1, a2, a3)"), (33, "spmm_coo(a1, a2, a3, a4)"), (34, "spmv_ell(a1, a2, a3)"),
                       (35, "spmm_ell(a1, a2, a3, a4)"), (36, "spmv_dia(a1, a2, a3)"), (37, "spmm_dia(a1, a2, a3, a4)"),
                       (40, "stmt_dispatch(a1, a2, a3, a4, a5, a6)")]
    used_ops = {int(r[0]) for prog in tables.values() for r in prog}
    # view sends/receives (ops 38/39) call view_dsd, which exists only when the program has a view geometry
    def _view_case(op, var, cases):
        if geoms1 and geoms4:
            body = (f"if (a3 == 1 or a4 == 1) {{ const {var} = view_dsd1(a2, a3, a4, a5);\n                   switch (a1) {{\n" + cases + "\n                       else => {},\n                   } }\n"
                    f"                   else {{ const {var} = view_dsd(a2, a3, a4, a5);\n                   switch (a1) {{\n" + cases + "\n                       else => {},\n                   } }")
        else:
            body = f"const {var} = {'view_dsd1' if geoms1 else 'view_dsd'}(a2, a3, a4, a5);\n                   switch (a1) {{\n" + cases + "\n                       else => {},\n                   }"
        return f"            {op} => {{ const words = a3 * a4; const u = @as(u16, a6); " + body + " },"
    VIEW_CASES = ("" if not geoms else _view_case(38, "src", send_cases) + "\n" + _view_case(39, "dst", recv_cases))
    KERNEL_CASES = "\n".join(f"            {op} => {{ {call}; }}," for op, call in KERNEL_DISPATCH if op in used_ops)
    _roots = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", KERNEL_CASES)) | {"mem", "view_dsd", "view_dsd1", "fmins", "fmaxs"}
    KERNELS, _kept = localgen.prune_library(KERNELS, _roots)
    if tiles: json.dump([[K.base, K.shapes] for K in tiles], open(f"{outdir}/tiles.json", "w"))
    if STMT_KERNELS: json.dump([sp.to_json() for sp in STMT_KERNELS], open(f"{outdir}/stmt_kernels.json", "w"))
    P = f'''// generated interpreter PE program ({arch}, SDK 1.4 semantics): {title}
// GEMM-shaped ops use the outer-product formulation (v2 of the single-PE benchmark) with comptime
// tile dims BM x BK x BN = {BM} x {BK} x {BN} and runtime base offsets.
// Completion protocol: one completion task per queue sets its bit in done_m; the interpreter
// owns `posted`.  WAIT / WAITM are re-checkable: if the required bits are not all set the PE
// backs up pc and suspends; stale/coalesced activations merely re-execute the wait.  WAITM waits
// only for the ops in its mask (a compute waits for the transfers touching its buffers and
// nothing else), so the other transfers overlap the compute.  The microthread of every async op
// is assigned by the table (at most {MAX_OUTSTANDING} outstanding, one per queue).
param memcpy_params;
param store_words: i16;
param prog: [{maxlen * 8}]i16;
{q_params}
const PROG_LEN: i16 = {maxlen};
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
const timestamp = @import_module("<time>");
const math = @import_module("<math>");
const tile_config = @import_module("<tile_config>");
const input_queue_config = tile_config.input_queue_config;
{ctrl_import}

var store = @zeros([store_words]{T});
var store_ptr: [*]{T} = &store;
var tsc = @zeros([3]u32); var tsc_start = @zeros([3]u16); var tsc_end = @zeros([3]u16);
var tsc_ptr: [*]u32 = &tsc;
var pc: i16 = 0;
var loop_pc: i16 = 0;
var iter: i16 = 0;
var posted: u16 = 0;
var done_m: u16 = 0;
var ut: u16 = 2;

{q_decl}
{fab_decl}
{ctrl_decl}

var store0 = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{1}} -> store[i] }});
fn mem(off: i16, words: i16) mem1d_dsd {{
    return @set_dsd_length(@increment_dsd_offset(store0, off, {T}), @as(u16, words));
}}
{VIEW_DSDS}

const BM: i16 = {BM}; const BK: i16 = {BK}; const BN: i16 = {BN};
var tmp = @zeros([{BM * BN}]{T});
// file-scope DSDs are `var` (F9): `const` DSDs are SSA values materialized at first use and fail the
// hw backend's dominance check after inlining

{KERNELS}

const step_id: local_task_id = @get_local_task_id(8);
{done_tasks}

fn finish() void {{
    timestamp.get_timestamp(&tsc_end);
    var borrow: u32 = 0;
    var i: i16 = 0;
    while (i < 3) : (i += 1) {{
        const a: u32 = @as(u32, tsc_end[i]);
        const b: u32 = @as(u32, tsc_start[i]) + borrow;
        if (a >= b) {{ tsc[i] = a - b; borrow = 0; }} else {{ tsc[i] = a + 65536 - b; borrow = 1; }}
    }}
    sys_mod.unblock_cmd_stream();
}}

task interp() void {{
    while (pc < PROG_LEN) {{
        const base: i16 = pc * 8;
        const op = prog[base];
        const a1 = prog[base + 1]; const a2 = prog[base + 2]; const a3 = prog[base + 3];
        const a4 = prog[base + 4]; const a5 = prog[base + 5]; const a6 = prog[base + 6]; const a7 = prog[base + 7];
        if (op == 8) {{
            // WAIT: every op posted since the last WAIT must have completed; otherwise suspend
            // WITHOUT consuming the instruction (a stale activation just re-checks)
            if ((posted & done_m) != posted) {{ return; }}
            posted = 0; done_m = 0; ut = 2;
            pc += 1;
            continue;
        }}
        if (op == 27) {{
            // WAITM: only the ops in mask a1 must have completed; the rest stay in flight (compute/comm overlap)
            const m: u16 = @as(u16, a1);
            if ((done_m & m) != m) {{ return; }}
            posted &= ~m; done_m &= ~m;
            pc += 1;
            continue;
        }}
        pc += 1;
        switch (op) {{
{KERNEL_CASES}
            20 => {{ loop_pc = pc; }},
            21 => {{ iter += 1; if (iter < a1) {{ pc = loop_pc; }} }},
            4 => {{ var d = mem(a1, a3); var s = mem(a2, a3); {ADDOP}(d, d, s); }},
            5 => {{ const src = mem(a2, a3); const words = a3; const u = @as(u16, a4);   // a4 = microthread id (table-assigned)
                   switch (a1) {{
{send_cases}
                       else => {{}},
                   }} }},
            6 => {{ const dst = mem(a2, a3); const words = a3; const u = @as(u16, a4);
                   switch (a1) {{
{recv_cases}
                       else => {{}},
                   }} }},
            28 => {{ const dst = mem(a2, a3); const words = a3; const u = @as(u16, a4);    // dst += stream
                   switch (a1) {{
{recvadd_cases}
                       else => {{}},
                   }} }},
            29 => {{ const src = mem(a3, a4); const words = a4; const u = @as(u16, a5);    // out stream = in stream + src
                   switch (a1 * 16 + a2) {{
{addfwd_cases}
                       else => {{}},
                   }} }},
{VIEW_CASES}
            9 => {{ finish(); return; }},
{op7_case}
            13 => {{ input_queue_config.encode_input_queue(@as(u16, a1), a2, false); }},   // rebind input queue a1 to color a2 (queue empty: preceded by WAIT)
            else => {{}},
        }}
    }}
}}

fn f_run() void {{
    timestamp.enable_tsc();
    timestamp.get_timestamp(&tsc_start);
    pc = 0; posted = 0; done_m = 0; ut = 2;
    @activate(step_id);
}}

comptime {{
    @bind_local_task(interp, step_id);
{bind_tasks}
{q_init}
    @export_symbol(store_ptr, "store");
    @export_symbol(tsc_ptr, "tsc");
    @export_symbol(f_run);
}}
'''
    open(os.path.join(outdir, "pe.csl"), "w").write(P)
    json.dump({f"{pe[0]},{pe[1]}": t for pe, t in tables.items()}, open(os.path.join(outdir, "prog.json"), "w"))
    json.dump({f"{pe[0]},{pe[1]}": {k: list(v) for k, v in m.items()} for pe, m in STORE_MAPS.items()}, open(os.path.join(outdir, "store_map.json"), "w"))
    json.dump({f"{pe[0]},{pe[1]}": {"iq": ({cid: q for q, cid in qm.initial.items()} if qm.dynamic else qm.iq), "oq": qm.oq} for pe, qm in qmaps.items()}, open(os.path.join(outdir, "queues.json"), "w"))
    open(os.path.join(outdir, "build.sh"), "w").write(f"""#!/bin/bash
set -e
cslc ./layout.csl --arch wse3 --fabric-dims={w + 7},{h + 2} --fabric-offsets=4,1 --memcpy --channels=1 -o out
cs_python run.py --name out
""")
    open(os.path.join(outdir, "run.py"), "w").write(f'''"""generic host for interpreter outputs: fills every PE's store from initial_store.json, runs,
reads the stores back, compares the blocks named in expected_store.json."""
import json, argparse, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="out"); ap.add_argument("--cmaddr", default=None)
args = ap.parse_args()
h, w, MAXSTORE = {h}, {w}, {maxstore}
init = json.load(open("initial_store.json")); expect = json.load(open("expected_store.json"))
runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
S_sym = runner.get_id("store"); T_sym = runner.get_id("tsc")
runner.load(); runner.run()
DT = np.{"float16" if dtype == "f16" else "float32"}; MT_ = MemcpyDataType.{"MEMCPY_16BIT" if dtype == "f16" else "MEMCPY_32BIT"}
def to_host(a): return a.ravel().view(np.uint16).astype(np.uint32) if DT == np.float16 else a.ravel()
buf = np.zeros((h, w, MAXSTORE), DT)
for key, vals in init.items():
    y, x = map(int, key.split(",")); v = np.array(vals, DT); buf[y, x, :len(v)] = v
runner.memcpy_h2d(S_sym, to_host(buf), 0, 0, w, h, MAXSTORE, streaming=False, data_type=MT_, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.launch("f_run", nonblock=False)
out_raw = np.zeros(h * w * MAXSTORE, np.uint32 if DT == np.float16 else np.float32)
runner.memcpy_d2h(out_raw, S_sym, 0, 0, w, h, MAXSTORE, streaming=False, data_type=MT_, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
out = out_raw.astype(np.uint16).view(np.float16).astype(np.float32) if DT == np.float16 else out_raw
T = np.zeros(h * w * 3, np.uint32)
runner.memcpy_d2h(T, T_sym, 0, 0, w, h, 3, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.stop()
out = out.reshape(h, w, MAXSTORE); T = T.reshape(h, w, 3)
np.save("store_device.npy", out)
err = 0.0
for key, blocks in expect.items():
    y, x = map(int, key.split(","))
    for name, (off, vals) in blocks.items():
        got = out[y, x, off:off + len(vals)]
        want = np.array([np.nan if v is None else v for v in vals], np.float32); m = ~np.isnan(want)   # None = don't-care
        err = max(err, float(np.abs(got[m] - want[m]).max()))
cycles = T[:, :, 0].astype(np.uint64) | (T[:, :, 1].astype(np.uint64) << 16) | (T[:, :, 2].astype(np.uint64) << 32)
print("max abs error over expected blocks:", err)
print("cycles: max", int(cycles.max()), "min", int(cycles.min()), "| model:", json.load(open("model.json")).get("predicted_cycles"))
''')
    open(os.path.join(outdir, "README.md"), "w").write(f"""# {title}
WSE-3 (SDK 1.4) interpreter-style output.  No switch positions; every route has ONE rx direction.
Dataflow kernels use the 8-color store-and-forward relay scheme (two parity colors per direction);
the 3D kernel uses chain colors.  Each PE binds <= {MAX_Q} receive colors to input queues {QBASE}..{QBASE + MAX_Q - 1}
and <= {MAX_Q} send colors to output queues {QBASE}..{QBASE + MAX_Q - 1} (only used queues are initialized);
microthreads 2..7 round-robin per WAIT round (<= {MAX_OUTSTANDING} outstanding).  Completion = one task per
queue + bitmask + re-checkable WAIT.  Program length {maxlen} instructions, uniform store {maxstore} words.
""")
    return {"maxlen": maxlen, "maxstore": maxstore, "colors": ncolors}
