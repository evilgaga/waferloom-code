import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Build initial_store.json / expected_store.json / model.json for an interpreter output by executing
the dataflow schedule numerically in numpy (block level) with the same store map the emitter used."""
import sys, os, json
sys.path.insert(0, _HERE); sys.path.insert(0, _ROOT)
import numpy as np
import dataflow as DF, schedule_v4 as S4


def blocks_of(M, b):
    nb = M.shape[0] // b
    return lambda i, j: M[i*b:(i+1)*b, j*b:(j+1)*b]


def run_numpy(S, mats, trace=None):
    """execute the DF schedule on real blocks: returns dict block-name -> final b x b array.
    trace (dict, optional): every write is appended as trace["name_i_j"] -> [value after the k-th write, ...] so the
    instruction-level executor can compare its own writes one by one (interp_numpy.TRACE)."""
    val = {}
    zero = getattr(S, "zero_init", set())
    for blk in S.initial:
        i, j = blk[-2], blk[-1]
        shp = (S.shape_of(blk) if hasattr(S, "shape_of") else None) or getattr(S, "shapes", {}).get(blk[0], (S.b, S.b))   # zero blocks take the block's true shape
        val[blk] = np.zeros(shp, np.float32) if blk in zero else mats[blk[0]](i, j).copy()
    def rec(outs):
        if trace is not None:
            for x in outs: trace.setdefault("_".join(map(str, x)), []).append(val[x].copy())
    for st in S.steps:
        # a `view` is an alias of a frame that the SEND of a later step reads; phase fusion puts the view in the step
        # of the op that wrote the frame, so the numpy execution runs every PE's real ops first and the views last
        ordered = [(pe, [o for o in ops if o[0] != "view"]) for pe, ops in st.ops.items()] + [(pe, [o for o in ops if o[0] == "view"]) for pe, ops in st.ops.items()]
        for pe, ops in ordered:
            for name, flops, ins, outs in ops:
                blks = list(outs) + [x for x in ins if x not in outs]
                if hasattr(S, "tile_key") and S.tile_key(name, pe, ins, outs) is not None:
                    import tilegen
                    K = S.tiles[S.tile_of[S.tile_key(name, pe, ins, outs)]]
                    for x, sh in zip(blks, K.shapes): val.setdefault(x, np.zeros(sh, np.float32))
                    tilegen.interpret(K, {arr: val[x] for arr, x in zip(K.args(), blks)})
                    rec(outs); continue
                stmt_ops = getattr(S, "stmt_ops", None)
                if stmt_ops and name in stmt_ops:        # statement ops (tensor_stmt): numpy semantics by einsum
                    val[outs[0]] = stmt_ops[name](*[val[x] for x in ins]); rec(outs); continue
                if name == "trsm":                       # X = L^{-1} B
                    L, B = (val[x] for x in ins); val[outs[0]] = np.linalg.solve(np.tril(L), B)
                elif name == "trsmrt":                   # X = B L^{-T}
                    L, B = (val[x] for x in ins); val[outs[0]] = np.linalg.solve(np.tril(L), B.T).T
                elif name == "view":                     # a rectangular view of my block(s), to be sent (dataflow.view_name)
                    v = DF.parse_view(outs[0][0]); nf = DF.view_frames(outs[0][0])[0]
                    rects = [val[x][v[1]:v[1] + v[2], v[3]:v[3] + v[4]].copy() for x in ins[:nf]]      # a bundle view stacks its members' rectangles
                    val[outs[0]] = rects[0] if nf == 1 else np.stack(rects)
                elif name == "land":                     # the received views land into my own block(s) (one op per exchange round)
                    nfo = len(outs)
                    for rv in ins[nfo:]:
                        v = DF.parse_view(rv[0]); nf = DF.view_frames(rv[0])[0]
                        for k in range(nf):
                            val[outs[k]][v[5]:v[5] + v[2], v[6]:v[6] + v[4]] = val[rv][k] if nf > 1 else val[rv]
                elif name == "add":
                    val[outs[0]] = val[ins[0]] + val[ins[1]]
                elif name == "copy":
                    val[outs[0]] = val[ins[0]].copy()
                elif name.startswith("spmv_") or name.startswith("spmm_"):   # dense semantics of the packed sparse-tile ops (sparse.py)
                    A_, x_, P_ = ins; val[P_] = val[P_] + val[A_] @ val[x_]
                elif name == "chol":
                    val[outs[0]] = np.linalg.cholesky(val[ins[0]])
                elif name == "gemm_add":
                    A_, B_, C_ = ins; val[C_] = val[C_] + val[A_] @ val[B_]
                elif name == "gemm_sub":
                    A_, B_, C_ = ins; val[C_] = val[C_] - val[A_] @ val[B_]
                elif name == "gemm_nt":
                    A_, B_, C_ = ins; val[C_] = val[C_] - val[A_] @ val[B_].T
                else:
                    L, X, C = ins
                    if S.name.startswith("chol"):
                        val[C] = val[C] - val[L] @ val[X].T
                    else:
                        val[C] = val[C] - val[L] @ val[X]
                rec(outs)
    return val


def make(kind, h, w, n, b, outdir, layers=(1, 1), layout="cyclic", S=None):
    """kind selects the test matrices and the reference; S (optional) is the schedule to execute -- when omitted
    the hand-written constructor of that kind is used (legacy behaviour)."""
    rng = np.random.default_rng(0)
    S_given = S
    if kind == "lu":
        A = rng.standard_normal((n, n)).astype(np.float32) + n * np.eye(n, dtype=np.float32)
        S = S_given; assert S is not None
        mats = {"A": blocks_of(A, b)}
        # unpivoted LU reference in float64
        M = A.astype(np.float64).copy()
        for k in range(n):
            M[k + 1:, k] /= M[k, k]; M[k + 1:, k + 1:] -= np.outer(M[k + 1:, k], M[k, k + 1:])
        Lf = (np.tril(M, -1) + np.eye(n)).astype(np.float32); Uf = np.triu(M).astype(np.float32); LUf = M.astype(np.float32)
        def want(blk):
            i, j = blk[1], blk[2]; sl = (slice(i * b, (i + 1) * b), slice(j * b, (j + 1) * b))
            if blk[0] == "L": return Lf[sl]
            if blk[0] == "U": return Uf[sl]
            if blk[0] == "A" and i == j: return LUf[sl]            # diagonal blocks hold packed L\U after the tile kernel
            return None
    elif kind == "gemm":
        A = rng.standard_normal((n, n)).astype(np.float32); B = rng.standard_normal((n, n)).astype(np.float32)
        S = S_given; assert S is not None, "gemm needs an explicit schedule"
        mats = {"A": blocks_of(A, b), "B": blocks_of(B, b), "C": lambda i, j: np.zeros((b, b), np.float32)}
        ref_full = (A.astype(np.float64) @ B.astype(np.float64)).astype(np.float32)
        want = lambda blk: ref_full[blk[1]*b:(blk[1]+1)*b, blk[2]*b:(blk[2]+1)*b] if blk[0] == "C" else None
    elif kind == "trsm":
        L = np.tril(rng.standard_normal((n, n)).astype(np.float32)) + n * np.eye(n, dtype=np.float32)
        B = rng.standard_normal((n, n)).astype(np.float32)
        S = S_given or DF.trsm_2d(h, w, n, n, b)
        mats = {"L": blocks_of(L, b), "B": blocks_of(B, b)}
        ref_full = np.linalg.solve(L, B)
        want = lambda blk: ref_full[blk[1]*b:(blk[1]+1)*b, blk[2]*b:(blk[2]+1)*b] if blk[0] == "X" else None
    elif kind == "chol25":
        G = rng.standard_normal((n, n)).astype(np.float32); A = (G @ G.T + n * np.eye(n)).astype(np.float32)
        S = S_given or DF.chol_25d(h, w, n, b, layers[0], layers[1])
        mats = {"A": blocks_of(A, b)}
        ref_full = np.linalg.cholesky(A.astype(np.float64)).astype(np.float32)
        want = lambda blk: ref_full[blk[-2]*b:(blk[-2]+1)*b, blk[-1]*b:(blk[-1]+1)*b] if blk[0] == "L" else None
    else:
        G = rng.standard_normal((n, n)).astype(np.float32); A = (G @ G.T + n * np.eye(n)).astype(np.float32)
        S = S_given or DF.chol_2d(h, w, n, b, layout=layout)
        mats = {"A": blocks_of(A, b)}
        ref_full = np.linalg.cholesky(A.astype(np.float64)).astype(np.float32)
        want = lambda blk: ref_full[blk[1]*b:(blk[1]+1)*b, blk[2]*b:(blk[2]+1)*b] if blk[0] == "L" else None
    return write_stores(S, mats, want, outdir, b, kind)


def write_stores(S, mats, want, outdir, b, kind="custom"):
    """the store-writing half of make(), usable with ANY (schedule, test matrices, reference) triple -- this is what
    agent/harness.py calls for kernels the agent wrote (mats / want come from the plugin's reference()).
    mats: block-array name -> (i, j) -> b x b numpy block;  want: block tuple -> expected array or None."""
    assert S.verify()[0]
    zero = getattr(S, "zero_init", set())
    val = run_numpy(S, mats)
    # sanity: numpy execution of the schedule reproduces the LAPACK answer
    err = max(float(np.nanmax(np.abs(val[blk] - want(blk)))) for blk in val if want(blk) is not None)      # NaN in want = don't care
    smap = json.load(open(os.path.join(outdir, "store_map.json")))
    init, expect = {}, {}
    for key, m in smap.items():
        y, x = map(int, key.split(",")); pe = (y, x)
        words = max((off + ln for off, ln in m.values()), default=0)     # idle PEs have an empty store map
        arr = np.zeros(words, np.float32)
        for name, (off, ln) in m.items():
            if name.startswith("_"):            # scratch slots (echo)
                continue
            blk = tuple([name.split("_")[0]] + [int(t) for t in name.split("_")[1:]])
            if blk in S.initial and S.home(blk) == pe and blk not in zero:
                data = mats[blk[0]](blk[-2], blk[-1])
                pack = getattr(S, "pack", None)                   # sparse tiles: packed CSR in the store (sparse.py)
                if pack: data = pack(blk, data)
                arr[off:off + ln] = np.asarray(data, np.float32).ravel()
            if want(blk) is not None and (pe, name) not in getattr(S, "stale_blocks", set()):
                # expected output blocks live on their home PE (owner computes)
                produced_here = any(pe2 == pe and out == blk for (pe2, opname, out) in S.required) or S.home(blk) == pe
                if produced_here:
                    wv = want(blk); packw = getattr(S, "pack_expect", None)      # pattern outputs: the store holds the values in nonzero order
                    if packw: wv = packw(blk, np.asarray(wv))
                    expect.setdefault(key, {})[name] = [off, np.asarray(wv).ravel().tolist()]
        init[key] = arr.tolist()
    json.dump(init, open(os.path.join(outdir, "initial_store.json"), "w"))
    json.dump(expect, open(os.path.join(outdir, "expected_store.json"), "w"))
    hw = S4.HW(gamma=1.5); r = S.cost(hw)
    # relay model: on wse3 the emitted code relays a line multicast hop by hop (store-and-forward),
    # so a multicast of B words to distance k costs k * (B*link + STAGE) instead of B + k
    import collectives as C
    relay = 0.0
    for st in S.steps:
        step_comm = 0.0
        for blk, src, axis, dests in st.comms:
            idx = src[1] if axis == "row" else src[0]
            far = max((abs((d[1] if axis == "row" else d[0]) - idx) for d in dests), default=0)
            step_comm = max(step_comm, far * (b * b * hw.link + C.STAGE))
        comp = max([sum(f for _, f, _, _ in ops) for ops in st.ops.values()] or [0.0]) * hw.gamma
        relay += step_comm + comp
    json.dump({"predicted_cycles": relay, "flood_model_cycles": r["cost"], "compute": r["compute"], "gamma": 1.5,
               "note": "predicted_cycles uses the store-and-forward relay model matching the emitted wse3 code"},
              open(os.path.join(outdir, "model.json"), "w"))
    print(f"{kind}: numpy execution of the schedule vs LAPACK max err {err:.2e}; initial/expected stores written; model {relay:.0f} cycles (relay) / {r['cost']:.0f} (flood)")
    return err


if __name__ == "__main__":
    make("trsm", 8, 8, 64, 8, _HERE + "/out_trsm_8x8")
    make("chol", 8, 8, 64, 8, _HERE + "/out_chol_8x8")
