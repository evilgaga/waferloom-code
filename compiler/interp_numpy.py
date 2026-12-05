"""Numpy executor for the interpreter instruction tables: runs every PE's program step by step
(a step ends at WAIT), moving real block data along the generated routes (fabsim) through
per-queue FIFOs.  This is the physical, end-to-end check for the interpreter outputs: tables,
queue binding, routes and initial stores are all exercised together."""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import numpy as np, json, os
from typing import Dict, Tuple
import sys
sys.path.insert(0, _ROOT)
import fabsim

OPP_DIR = {"E": "E", "W": "W", "N": "N", "S": "S"}


MATVEC_DIMS = (1, 1)
STENCIL_DIMS = (1, 1)
TRANSPOSE_B = 1
TILES = []          # tilegen.Kernel instances in op-id order
STMT_KERNELS = []   # kernelgen.Spec in op-id order (op 40)

TRACE = None          # (trace dict from make_initial_store.run_numpy(..., trace=...), tolerance): compare every write
TRACE_LOG = []        # [(pe, pc, op, block, k-th write, err)] mismatches found (first MAX_TRACE_LOG)
MAX_TRACE_LOG = 10


def run(outdir: str, h: int, w: int, f, initial: Dict[str, np.ndarray]):
    tables = {tuple(map(int, k.split(","))): v for k, v in json.load(open(os.path.join(outdir, "prog.json"))).items()}
    # ---- write tracing (diagnosis): block name of a store offset per PE, write counters, comparison hook
    smap = {}
    if TRACE is not None and os.path.exists(os.path.join(outdir, "store_map.json")):
        for k, m in json.load(open(os.path.join(outdir, "store_map.json"))).items():
            smap[tuple(map(int, k.split(",")))] = {int(off): (name, int(ln)) for name, (off, ln) in m.items()}
    wcount: Dict = {}
    TRACE_LOG.clear()
    def wrote(pe, off, pcnow, op):
        if TRACE is None or pe not in smap or off not in smap[pe]: return
        name, ln = smap[pe][off]; tr, tol = TRACE
        k = wcount.get((pe, name), 0); wcount[(pe, name)] = k + 1
        if name not in tr or k >= len(tr[name]): return
        got = store[pe][off:off + ln]; want = np.asarray(tr[name][k], np.float32).ravel()
        err = float(np.abs(got - want).max()) if got.shape == want.shape else float("inf")
        if err > tol and len(TRACE_LOG) < MAX_TRACE_LOG: TRACE_LOG.append((pe, pcnow, op, name, k, err))
    queues = {tuple(map(int, k.split(","))): v for k, v in json.load(open(os.path.join(outdir, "queues.json"))).items()}
    maxstore = max(len(v) for v in initial.values()) if initial else 1
    store = {pe: np.zeros(maxstore, np.float32) for pe in tables}
    for k, v in initial.items():
        pe = tuple(map(int, k.split(","))); store[pe][:len(v)] = v
    # routing: static table for a Fabric; for a SwitchFabric the table is dynamic -- each (PE, color) sits at a
    # position index that advances when a SWITCH_ADV (op 7) passes its router
    switched = hasattr(f, "position_at")
    pos_idx: Dict = {}
    def cur_table():
        if not switched:
            return fabsim.route_table(f)
        tbl = {}
        for c in f.colors:
            for pe, pos in c.positions.items():
                k = pos_idx.get((pe, c.cid), 0)
                k = k % len(pos) if getattr(__import__("fabric"), "RING_SWITCH", False) else min(k, len(pos) - 1)
                tbl[(pe, c.cid)] = pos[k]
        return tbl
    tbl = cur_table()
    def advance(src, cid):
        """SWITCH_ADV from src on color cid: follows the CURRENT route from the source router outward and
        advances every router it passes (source included)"""
        nonlocal tbl
        visited = {src}; frontier = [src]
        while frontier:
            pe = frontier.pop()
            rx, tx = tbl.get((pe, cid), (frozenset(), frozenset()))
            for d in tx:
                if d == "RAMP": continue
                dy, dx = fabsim.MOVE[d]; nxt = (pe[0] + dy, pe[1] + dx)
                if 0 <= nxt[0] < h and 0 <= nxt[1] < w and nxt not in visited and (nxt, cid) in tbl:
                    visited.add(nxt); frontier.append(nxt)
        for pe in visited:
            pos_idx[(pe, cid)] = pos_idx.get((pe, cid), 0) + 1
        tbl = cur_table()
    pc = {pe: 0 for pe in tables}; loop_pc = {pe: 0 for pe in tables}; iters = {pe: 0 for pe in tables}
    fifo: Dict[Tuple[Tuple[int, int], int], list] = {}
    done = {pe: False for pe in tables}
    pending: Dict[Tuple[int, int], list] = {pe: [] for pe in tables}   # PE -> posted receives not yet satisfied (q, cid, off, words)
    blocked: Dict[Tuple[int, int], object] = {}        # PE -> queues it waits for: "ALL" (WAIT) or a set of queues (WAITM)
    qstate: Dict = {}                                     # PE -> current input-queue -> color binding (REBIND updates it)
    QBASE, MAX_Q = 2, 6
    def is_blocked(pe):
        b = blocked.get(pe)
        if b is None: return False
        if isinstance(b, tuple) and b[0] == "STREAM":          # waiting for stream data on these queues
            iqm = qstate.get(pe, {}); return any(not fifo.get((pe, iqm.get(q, -1))) for q in b[1])
        return any(b == "ALL" or q in b for q, *_ in pending[pe])
    guard = 0
    while not all(done.values()):
        guard += 1; assert guard < 100000
        progressed = False
        # phase 1: every unblocked PE runs until its next WAIT / WAITM / END, issuing sends and posting receives
        for pe in sorted(tables, key=lambda p: pc[p]):
            prog = tables[pe]
            if done[pe] or is_blocked(pe): continue
            blocked.pop(pe, None)
            if pe not in qstate:
                qstate[pe] = {int(q): int(c) for c, q in queues[pe]["iq"].items()}
            iq = qstate[pe]; oq = {int(q): int(c) for c, q in queues[pe]["oq"].items()}
            s = store[pe]; recvs = []
            while pc[pe] < len(prog):
                op, a1, a2, a3, a4, a5, a6, a7 = prog[pc[pe]]; pc[pe] += 1; progressed = True
                if op in (1, 10):
                    sign = 1.0 if op == 1 else -1.0
                    A = s[a2:a2 + a4 * a5].reshape(a4, a5); B = s[a3:a3 + a5 * a6].reshape(a5, a6)
                    s[a1:a1 + a4 * a6] += (sign * A @ B).ravel()
                elif op == 11:
                    A = s[a2:a2 + a4 * a5].reshape(a4, a5); B = s[a3:a3 + a6 * a5].reshape(a6, a5)
                    s[a1:a1 + a4 * a6] -= (A @ B.T).ravel()
                elif op == 2:
                    L = np.tril(s[a2:a2 + a4 * a4].reshape(a4, a4)); B = s[a3:a3 + a4 * a4].reshape(a4, a4)
                    s[a1:a1 + a4 * a4] = np.linalg.solve(L, B).ravel()
                elif op == 12:
                    L = np.tril(s[a2:a2 + a4 * a4].reshape(a4, a4)); B = s[a3:a3 + a4 * a4].reshape(a4, a4)
                    s[a1:a1 + a4 * a4] = np.linalg.solve(L, B.T).T.ravel()
                elif op == 3:
                    A = s[a2:a2 + a3 * a3].reshape(a3, a3)
                    s[a1:a1 + a3 * a3] = np.linalg.cholesky(np.tril(A) + np.tril(A, -1).T).ravel()
                elif op == 4:
                    s[a1:a1 + a3] += s[a2:a2 + a3]
                elif op == 40:                       # generated statement kernel on the packed store (kernelgen)
                    STMT_KERNELS[a1].run(s, a2, [a3, a4, a5], a6)
                elif 30 <= op <= 37:                 # sparse tile ops on packed csr/coo/ell/dia tiles (sparse.py)
                    N = a4 if op % 2 == 1 else 1
                    def axpy(r, c, v): s[a1 + r * N:a1 + (r + 1) * N] += v * s[a3 + c * N:a3 + (c + 1) * N]
                    if op in (30, 31):
                        nrows = int(s[a2]); nnz = int(s[a2 + 1]); rp = a2 + 2; ci = rp + nrows + 1; va = ci + nnz
                        for r in range(nrows):
                            for k in range(int(s[rp + r]), int(s[rp + r + 1])): axpy(r, int(s[ci + k]), s[va + k])
                    elif op in (32, 33):
                        nnz = int(s[a2]); ri = a2 + 1; ci = ri + nnz; va = ci + nnz
                        for k in range(nnz): axpy(int(s[ri + k]), int(s[ci + k]), s[va + k])
                    elif op in (34, 35):
                        nrows = int(s[a2]); L = int(s[a2 + 1]); ci = a2 + 2; va = ci + nrows * L
                        for r in range(nrows):
                            for q in range(r * L, (r + 1) * L): axpy(r, int(s[ci + q]), s[va + q])
                    else:
                        nrows = int(s[a2]); ncols = int(s[a2 + 1]); nd = int(s[a2 + 2]); offs = a2 + 3; va = offs + nd
                        for dd in range(nd):
                            off = int(s[offs + dd]); rlo = max(0, -off); rhi = min(nrows, ncols - off)
                            for r in range(rlo, rhi): axpy(r, r + off, s[va + dd * nrows + r])
                elif op == 14:
                    MT, NT = MATVEC_DIMS
                    s[a1:a1 + NT] += s[a2:a2 + MT] @ s[a3:a3 + MT * NT].reshape(MT, NT)
                elif op == 15:
                    NT = MATVEC_DIMS[0]; T = s[a1:a1 + NT * NT].reshape(NT, NT); jl = a4
                    ljj = np.sqrt(T[jl, jl]); T[jl, jl] = ljj; s[a3] = ljj
                    seg = np.zeros(NT, np.float32); seg[jl + 1:] = T[jl + 1:, jl] / ljj; T[jl + 1:, jl] = seg[jl + 1:]; s[a2:a2 + NT] = seg
                elif op == 16:
                    NT = MATVEC_DIMS[0]; T = s[a1:a1 + NT * NT].reshape(NT, NT); jl = a4
                    seg = T[:, jl] / s[a2]; T[:, jl] = seg; s[a3:a3 + NT] = seg
                elif op == 17:
                    NT = MATVEC_DIMS[0]; T = s[a1:a1 + NT * NT].reshape(NT, NT)
                    T -= np.outer(s[a2:a2 + NT], s[a3:a3 + NT])
                elif op == 18:
                    bx, by = STENCIL_DIMS; U = s[a1:a1 + bx * by].reshape(bx, by)
                    s[a2:a2 + by] = U[0]; s[a3:a3 + by] = U[-1]; s[a4:a4 + bx] = U[:, 0]; s[a5:a5 + bx] = U[:, -1]
                elif op == 19:
                    bx, by = STENCIL_DIMS; U = s[a1:a1 + bx * by].reshape(bx, by)
                    P = np.zeros((bx + 2, by + 2), np.float32); P[1:-1, 1:-1] = U
                    P[0, 1:-1] = s[a3:a3 + by]; P[-1, 1:-1] = s[a4:a4 + by]; P[1:-1, 0] = s[a5:a5 + bx]; P[1:-1, -1] = s[a6:a6 + bx]
                    s[a1:a1 + bx * by] = (0.25 * (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:])).ravel()
                elif op == 23:
                    bx, by = STENCIL_DIMS; U = s[a1:a1 + bx * by].reshape(bx, by)
                    s[a2:a2 + bx] = U[:, 0]; s[a3:a3 + bx] = U[:, -1]
                elif op == 24:
                    bx, by = STENCIL_DIMS; U = s[a1:a1 + bx * by].reshape(bx, by)
                    s[a2] = s[a4]; s[a2 + 1:a2 + by + 1] = U[0]; s[a2 + by + 1] = s[a5]
                    s[a3] = s[a4 + bx - 1]; s[a3 + 1:a3 + by + 1] = U[-1]; s[a3 + by + 1] = s[a5 + bx - 1]
                elif op == 25:
                    bx, by = STENCIL_DIMS; U = s[a1:a1 + bx * by].reshape(bx, by)
                    P = np.zeros((bx + 2, by + 2), np.float32); P[1:-1, 1:-1] = U
                    P[0, :] = s[a3:a3 + by + 2]; P[-1, :] = s[a4:a4 + by + 2]; P[1:-1, 0] = s[a5:a5 + bx]; P[1:-1, -1] = s[a6:a6 + bx]
                    s[a1:a1 + bx * by] = (0.125 * (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:] + P[:-2, :-2] + P[:-2, 2:] + P[2:, :-2] + P[2:, 2:])).ravel()
                if op in (1, 10, 11, 2, 12, 3, 4, 14): wrote(pe, a1, pc[pe] - 1, op)
                if op == 26:
                    import tilegen
                    K = TILES[a1]; offs = [a2, a3, a4, a5, a6, a7]; streams = getattr(K, "streams", {})
                    # stream arguments are read from their input queue when the kernel runs: block until the data is there
                    need = [(arr, q) for arr, q in zip(K.args(), offs) if arr in streams]
                    if any(not fifo.get((pe, iq[q])) for arr, q in need):
                        pc[pe] -= 1; blocked[pe] = ("STREAM", {q for arr, q in need if not fifo.get((pe, iq[q]))}); break
                    arrays = {}
                    for arr, o, sh in zip(K.args(), offs, K.shapes):
                        if arr in streams:
                            p = fifo[(pe, iq[o])].pop(0); assert len(p) == int(np.prod(sh)), (pe, arr, len(p), sh)
                            arrays[arr] = np.array(p, np.float32).reshape(sh)
                        else:
                            arrays[arr] = s[o:o + int(np.prod(sh))].reshape(sh)                       # views: in place
                    try: tilegen.interpret(K, arrays)
                    except Exception as e:
                        raise RuntimeError(f"tile kernel {K.name} raised {type(e).__name__}: {e} on PE {pe} at pc {pc[pe] - 1}" + (f"; first traced divergences: {TRACE_LOG[:3]}" if TRACE_LOG else "")) from e
                    wrote(pe, a2, pc[pe] - 1, op)                                                      # the first array is the output
                elif op == 22:
                    bb = a3; s[a1:a1 + bb * bb] = s[a2:a2 + bb * bb].reshape(bb, bb).T.ravel()
                elif op == 20:
                    loop_pc[pe] = pc[pe]
                elif op == 21:
                    iters[pe] += 1
                    if iters[pe] < a1: pc[pe] = loop_pc[pe]
                elif op in (5, 45):                               # 45: blocking send (its data leaves before the next instruction)
                    cid = oq[a1]; payload = s[a2:a2 + a3].copy()
                    rx, tx = tbl[(pe, cid)]
                    for d in tx:
                        if d == "RAMP":
                            fifo.setdefault((pe, cid), []).append(payload)
                        else:
                            for dest, pl in fabsim.inject(tbl, h, w, pe, cid, d, payload).items():
                                for p in pl: fifo.setdefault((dest, cid), []).append(p)
                elif op == 6:
                    pending[pe].append((a1, iq[a1], a2, a3, None))
                elif op in (38, 46):                              # send a 2-D view (46: blocking): rows a3 x cols a4, row stride a5, at a2 (a7: nf frames, frame stride)
                    nf, fs = (a7 // 65536, a7 % 65536) if a7 else (1, 0)
                    cid = oq[a1]; payload = np.concatenate([s[a2 + f * fs + r * a5:a2 + f * fs + r * a5 + a4] for f in range(nf) for r in range(a3)]).astype(np.float32)
                    rx, tx = tbl[(pe, cid)]
                    for d in tx:
                        if d == "RAMP": fifo.setdefault((pe, cid), []).append(payload)
                        else:
                            for dest, pl in fabsim.inject(tbl, h, w, pe, cid, d, payload).items():
                                for pp in pl: fifo.setdefault((dest, cid), []).append(pp)
                elif op == 39:                                    # land into a 2-D view (a7: nf frames, frame stride)
                    nf, fs = (a7 // 65536, a7 % 65536) if a7 else (1, 0)
                    pending[pe].append((a1, iq[a1], a2, a3 * a4 * nf, ("view", a3, a4, a5, nf, fs)))
                elif op == 43:                                    # blocking Y += stream
                    pending[pe].append((a1, iq[a1], a2, a3, ("add",))); blocked[pe] = {a1}; break
                elif op == 44:                                    # blocking out = in + Y
                    pending[pe].append((a1, iq[a1], a3, a4, ("fwd", oq[a2]))); blocked[pe] = {a1}; break
                elif op == 41:                                    # blocking receive: posted, then the PE waits for THIS queue
                    pending[pe].append((a1, iq[a1], a2, a3, None)); blocked[pe] = {a1}; break
                elif op == 42:
                    nf, fs = (a7 // 65536, a7 % 65536) if a7 else (1, 0)
                    pending[pe].append((a1, iq[a1], a2, a3 * a4 * nf, ("view", a3, a4, a5, nf, fs))); blocked[pe] = {a1}; break
                elif op == 28:                                    # Y += stream
                    pending[pe].append((a1, iq[a1], a2, a3, ("add",)))
                elif op == 29:                                    # out stream = in stream + Y
                    pending[pe].append((a1, iq[a1], a3, a4, ("fwd", oq[a2])))
                elif op == 13:
                    assert all(q != a1 for q, *_ in pending[pe]), f"REBIND of queue {a1} on {pe} with a receive in flight"
                    iq[a1] = a2
                elif op == 7:
                    advance(pe, oq[a1])
                elif op == 8:
                    blocked[pe] = "ALL"; break
                elif op == 27:
                    blocked[pe] = {QBASE + i for i in range(MAX_Q) if a1 & (1 << i)}; break
                elif op == 9:
                    assert not pending[pe], f"END on {pe} with receives in flight"
                    done[pe] = True; break
            if pe in blocked and not is_blocked(pe):
                blocked.pop(pe)                           # the wait is already satisfied: runs again next sweep
        # phase 2: satisfy posted receives from the per-(PE, color) FIFOs, in program order per queue
        # (receives on different queues complete independently, as on the hardware)
        for pe in tables:
            rl = pending[pe]; seen = set(); i = 0
            while i < len(rl):
                q, cid, off, words, mode = rl[i]
                if q in seen or not fifo.get((pe, cid)):
                    seen.add(q); i += 1; continue
                p = fifo[(pe, cid)].pop(0); assert len(p) == words, (pe, cid, len(p), words)
                if mode is None: store[pe][off:off + words] = p
                elif mode[0] == "view":
                    nr, nc, stride, nf, fs = mode[1:]
                    for f in range(nf):
                        for r in range(nr): store[pe][off + f * fs + r * stride:off + f * fs + r * stride + nc] = p[(f * nr + r) * nc:(f * nr + r + 1) * nc]
                elif mode[0] == "add": store[pe][off:off + words] += p; wrote(pe, off, -1, 28)
                else:                                            # fwd: inject the sum on the output color
                    payload = (p + store[pe][off:off + words]).astype(np.float32); ocid = mode[1]
                    rx, tx = tbl[(pe, ocid)]
                    for d in tx:
                        if d == "RAMP": fifo.setdefault((pe, ocid), []).append(payload)
                        else:
                            for dest, pl in fabsim.inject(tbl, h, w, pe, ocid, d, payload).items():
                                for pp in pl: fifo.setdefault((dest, ocid), []).append(pp)
                rl.pop(i); progressed = True
        assert progressed, f"deadlock: {len(blocked)} PEs blocked, e.g. {[(pe, blocked[pe], pending[pe][:2]) for pe in list(blocked)[:2]]}"
    leftovers = {k: len(v) for k, v in fifo.items() if v}
    assert not leftovers, f"undelivered payloads: {list(leftovers.items())[:5]}"
    return store
