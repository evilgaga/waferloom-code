"""
Extraction from the SpMV identity closure (2026-11-27), per README_experiments 19.1.

spmv_egraph.py proves the closure of I1..I5 contains every point of sparse.py's enumerated search and more.  This
file EXTRACTS from that closure instead of enumerating: it walks the same space of terms (every row / column cut from
a candidate cut set, every bracketing of the column partials, every x segmentation per PE column) with a cost that is
compositional because the mapping is fixed to recursive bisection of the PE grid:

  leaf   blk(rows, cols) on one PE (pr, pc), x cast from the top of the PE column, optionally in k serial segments
         (k in XPS): the s-th segment's cast lands at w_s = TASK + HOP_PT*pr + LINK_W*words(0..s), and the PE
         computes segment s once both the previous segment is done and segment s has landed, paying SEG per wait:
             done_s = max(done_{s-1}, w_s) + SEG + tile(nnz_s, rows)     -- the overlap xp is for, against SEG per segment
  I1 ||   add( blk(c0, m) on PE columns [pc0, pm),  blk(m, c1) on [pm, pc1) ):   the right holder (pm) sends its
         partial to the left holder (pc0), priced as cost_dag.simulate prices it with stream_fuse: a locally computed
         partial arrives TASK + HOP + HOP_PT*hops + LINK_W*words + TASK after it is ready; a partial that is itself a
         fused sum streams on cut-through, so the words term cancels on forwarded links; the add is fused into the
         receive (done = max(left done, arrival) + TASK) and does not pay SEG.  This is why a chain is cheap: a link
         of a chain costs 2*TASK + HOP + hops, not a vector add plus a wait.
  I2     cat over row blocks, one PE row each: rows are independent, cost = max over PE rows (no message)

The column structure is shared by all PE rows (x_j is cast down a column, so every row needs the same column cuts);
each DP state therefore carries a vector over the h PE rows and states are compared by the max of that vector.
That comparison is a heuristic (max of a sum is not the sum of maxes), as is the whole cost: no link contention, no
relay fall-back, no colour budget.  So the extractor returns the top-K structurally different candidates and
sparse.spmv_search's calib2 (cost_dag.simulate) ranks them -- the e-graph prunes, calib2 judges, hardware calibrates.

Candidate cut sets (19.1): uniform k-cuts and equal-nnz k-cuts for k in {h, 2h, 4h} on rows (w, 2w, 4w on columns),
capped at MAX_CUTS points per dimension, so an nnz-weighted boundary is exact where it matters and the state space
stays at the e-graph's size (~300 column ranges x 36 PE-column rectangles).

Mapping restrictions (deliberate): one row block per PE row; column cuts shared by all rows; one PE holds one
contiguous column range (plus its serial segments); the reduction tree is any bracketing of contiguous ranges.
Not in the space: a PE holding two non-adjacent ranges, 2-D PE rectangles for one row block, reorder (applied before,
as sparse.reorder), stationary = X (a transposed call of the same extractor -- not wired yet).
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler"))
import numpy as np
import sparse as SP

# calib2's constants (cost_dag.simulate(S, 5, 0.5, 5, HOP_PT=1, SEG=40))
HOP, LINK_W, TASK, HOP_PT, SEG = 5.0, 0.5, 5.0, 1.0, 40.0
XPS = (1, 2, 4)
MAX_CUTS = 28


def cut_candidates(profile, k, mults=(1, 2, 4), cap=MAX_CUTS):
    """candidate boundaries: uniform and equal-nnz cuts for k, 2k, 4k blocks; sorted, unique, capped"""
    L = len(profile); cum = np.concatenate([[0], np.cumsum(profile, dtype=np.float64)]); total = cum[-1]
    pts = {0, L}
    for mlt in mults:
        kk = k * mlt
        for i in range(1, kk):
            pts.add(L * i // kk)
            pts.add(int(np.searchsorted(cum, total * i / kk)))
    pts = sorted(p for p in pts if 0 <= p <= L)
    if len(pts) > cap:       # thin the interior evenly, keep the equal-nnz k-cut points
        keep = {0, L} | {int(np.searchsorted(cum, total * i / k)) for i in range(1, k)}
        room = cap - len(keep)
        if room <= 0: return sorted(keep)                      # the must-keep points alone fill the budget
        inner = [p for p in pts if p not in keep]; step = -(-len(inner) // room)        # ceil: at most `room` sampled points
        pts = sorted(keep | set(inner[::step]))
    return pts


_TC = {}
def tile_cost_slice(A, r0, r1, c0, c1, N):
    """sparse.tile_cycles of the cheapest format for the tile A[r0:r1, c0:c1] (the same per-tile argmin that
    choose_formats('auto') makes), cached per slice"""
    key = (id(A), r0, r1, c0, c1, N)
    if key not in _TC:
        t = A[r0:r1, c0:c1]
        if not t.any(): _TC[key] = 0.0
        else:
            st = SP.tile_stats(t); _TC[key] = min(SP.tile_cycles(st, f, N) for f in SP.FORMATS)
    return _TC[key]


def extract(A, h, w, N=1, rbnd=None, xps=XPS, seg=None, link_w=None):
    """DP over (column range, PE-column rectangle) with a cost vector over the h PE rows.  Returns the DP-optimal
    design {cost, cbnd, xp (per PE column), tree (nested tuple of PE columns)}; seg / link_w override the constants
    (the top-K candidate set is the union of the optima under a few constant settings, see candidates())."""
    global SEG, LINK_W
    SEG0, LW0 = SEG, LINK_W
    if seg is not None: SEG = seg
    if link_w is not None: LINK_W = link_w
    try: return _extract(A, h, w, N, rbnd, xps)
    finally: SEG, LINK_W = SEG0, LW0


def _extract(A, h, w, N, rbnd, xps):
    n, m = A.shape
    rbnd = rbnd or SP.partition(A, h, w, "nnz")[0]
    cc = cut_candidates(np.count_nonzero(A, axis=0), w)                       # candidate column cuts
    C = len(cc)
    # nnz of A[rows of PE row i, cc[a]:cc[b]] for every candidate range, via a prefix sum over columns per PE row
    nzrow = np.zeros((h, m + 1), np.int64)
    for i in range(h): nzrow[i, 1:] = np.cumsum(np.count_nonzero(A[rbnd[i]:rbnd[i+1], :], axis=0))
    rows = np.array([rbnd[i+1] - rbnd[i] for i in range(h)], np.float64)
    pr = np.arange(h, dtype=np.float64)                                       # hop distance from the x source (top)
    INF = float("inf")

    def nnz_vec(a, b): return nzrow[:, cc[b]] - nzrow[:, cc[a]]                # per PE row

    # ---- leaf: range [a, b) on one PE column, best over xps.  Returns (done vector, w vector, xp)
    leaf_cache = {}
    def leaf(a, b):
        key = (a, b)
        if key in leaf_cache: return leaf_cache[key]
        c0, c1 = cc[a], cc[b]; best = None
        for k in xps:
            if c1 - c0 < k: continue
            seg = [c0 + (c1 - c0) * s // k for s in range(k + 1)]
            done = np.zeros(h); wl = np.zeros(h); words = 0.0
            for s in range(k):
                words += (seg[s+1] - seg[s]) * N
                ws = TASK + HOP_PT * pr + LINK_W * words
                comp = np.array([tile_cost_slice(A, rbnd[i], rbnd[i+1], seg[s], seg[s+1], N) for i in range(h)])
                done = np.maximum(done, ws) + SEG + comp          # SEG: the PE waits for this segment (one wait per receive, as calib2 charges it)
                if s == 0: wl = ws
            if best is None or done.max() < best[0].max(): best = (done, wl, k)
        leaf_cache[key] = best
        return best

    # ---- DP state: (a, b, p0, p1) = column range [cc[a], cc[b]) on PE columns [p0, p1)
    memo = {}
    def solve(a, b, p0, p1):
        key = (a, b, p0, p1)
        if key in memo: return memo[key]
        npe = p1 - p0
        if b - a < npe or npe < 1: memo[key] = (None, None); return memo[key]
        if npe == 1:
            done, wl, k = leaf(a, b); memo[key] = ((done, False), ("leaf", a, b, p0, k)); return memo[key]
        best = (None, None)
        for pm in range(p0 + 1, p1):
            for mcut in range(a + 1, b):
                if mcut - a < pm - p0 or b - mcut < p1 - pm: continue
                dl, chl = solve(a, mcut, p0, pm); dr, chr_ = solve(mcut, b, pm, p1)
                if dl is None or dr is None: continue
                ht = fused_add(dl, dr, pm - p0)
                if best[0] is None or ht[0].max() < best[0][0].max(): best = (ht, ("add", chl, chr_))
        memo[key] = best
        return best

    def fused_add(L, R, hops):
        """(tail, streamed) of the sum at the left holder, exactly as cost_dag.simulate prices it with stream_fuse:
        a partial computed locally (leaf) is posted TASK after it is ready and arrives HOP + HOP_PT*hops + LINK_W*words
        + TASK later; a partial that is itself a fused sum streams on cut-through -- its head leaves LINK_W*words
        before its tail is ready, so the words term cancels on every forwarded link.  The add is fused into the receive
        (end = max(local, arrival) + TASK) and ignores the holder's SEG (the fused add runs in the receive task)."""
        tail_in = R[0] + TASK + HOP + HOP_PT * hops + TASK + (0.0 if R[1] else LINK_W * rows * N)
        return (np.maximum(L[0], tail_in) + TASK, True)

    (done, _), choice = solve(0, C - 1, 0, w)

    def decode(ch, out):
        if ch[0] == "leaf":
            _, a, b, p, k = ch; out["cuts"][p] = (cc[a], cc[b]); out["xp"][p] = k; return p
        return (decode(ch[1], out), decode(ch[2], out))
    out = {"cuts": {}, "xp": {}}; tree = decode(choice, out)
    cbnd = [out["cuts"][p][0] for p in range(w)] + [out["cuts"][w - 1][1]]
    best = {"cost": float(done.max()), "cost_rows": [round(float(v)) for v in done], "cbnd": cbnd, "xp": [out["xp"][p] for p in range(w)], "tree": tree, "rbnd": list(rbnd), "candidates": C}
    return best


def candidates(A, h, w, N=1, splits=("uniform", "nnz")):
    """the top-K set handed to calib2: DP optima under perturbed constants (SEG x 0.5 / 1 / 2, LINK_W x 1 / 2) and
    restricted x segmentations ({1}, {1,2}, {1,2,4}), for each row split; de-duplicated"""
    out, seen = [], set()
    for split in splits:
        rbnd = SP.partition(A, h, w, split)[0]
        for seg in (0.5 * SEG, SEG, 2 * SEG):
            for lw in (LINK_W, 2 * LINK_W):
                for xps in ((1,), (1, 2), (1, 2, 4)):
                    ex = extract(A, h, w, N, rbnd, xps, seg, lw)
                    key = (tuple(ex["rbnd"]), tuple(ex["cbnd"]), tuple(ex["xp"]), tree_str(ex["tree"]))
                    if key in seen: continue
                    seen.add(key); ex["split"] = split; ex["variant"] = (seg, lw, xps); out.append(ex)
        # the DP's cut points under the two canonical trees with a uniform xp (cheap extra members: the DP's cuts are
        # its strongest output, its tree choice the one the proxy gets least right)
        for ex0 in [e for e in out if e["split"] == split]:
            for tree in ("chain", "binary"):
                for k in (1, 2):
                    ex = dict(ex0); ex["tree"] = tree; ex["xp"] = [k] * w; ex["cost"] = design_cost(A, h, w, N, ex["rbnd"], ex["cbnd"], ex["xp"], tree)
                    key = (tuple(ex["rbnd"]), tuple(ex["cbnd"]), tuple(ex["xp"]), tree)
                    if key in seen: continue
                    seen.add(key); out.append(ex)
    return out


def calib2_of(A, X, h, w, N, ex):
    import cost_dag as CD, make_initial_store as MIS
    tiles = {(i, j): A[ex["rbnd"][i]:ex["rbnd"][i+1], ex["cbnd"][j]:ex["cbnd"][j+1]] for i in range(h) for j in range(w)}
    fmts = SP.choose_formats(h, w, tiles, N, "auto")
    # an x-pipelining depth cannot exceed its column block's width (a narrow block from a skewed cut, e.g. R-MAT):
    # clamp it, and keep the clamped value in the design so the package is built with it (2026-12-03)
    xp = ex["xp"]
    if isinstance(xp, (list, tuple)): ex["xp"] = [max(1, min(int(x), ex["cbnd"][j+1] - ex["cbnd"][j])) for j, x in enumerate(xp)]
    g = SP.spmv_dag(h, w, A, N, ex["tree"], fmts, ex["xp"], (ex["rbnd"], ex["cbnd"])); S, mats = SP.spmv_schedule(g, h, w, A, X)
    ok, why = S.verify(); assert ok, why
    val = MIS.run_numpy(S, mats); ref = (A.astype(np.float64) @ X.astype(np.float64)).astype(np.float32)
    err = max(float(np.abs(val[("P", i, 0)] - ref[ex["rbnd"][i]:ex["rbnd"][i+1]]).max()) for i in range(h))
    return round(CD.predict(S)), err, S, mats, g        # the one model (2026-12-03; was calib2)


def design_cost(A, h, w, N, rbnd, cbnd, xp, tree):
    """the DP's cost of a GIVEN design (to compare the proxy with calib2 on the same point)"""
    n, m = A.shape
    nzrow = np.zeros((h, m + 1), np.int64)
    for i in range(h): nzrow[i, 1:] = np.cumsum(np.count_nonzero(A[rbnd[i]:rbnd[i+1], :], axis=0))
    rows = np.array([rbnd[i+1] - rbnd[i] for i in range(h)], np.float64); pr = np.arange(h, dtype=np.float64)
    xps = list(xp) if isinstance(xp, (list, tuple)) else [xp] * w
    def leafc(j):
        c0, c1 = cbnd[j], cbnd[j+1]; k = xps[j]; seg = [c0 + (c1 - c0) * s // k for s in range(k + 1)]
        done = np.zeros(h); words = 0.0
        for s in range(k):
            words += (seg[s+1] - seg[s]) * N; ws = TASK + HOP_PT * pr + LINK_W * words
            done = np.maximum(done, ws) + SEG + np.array([tile_cost_slice(A, rbnd[i], rbnd[i+1], seg[s], seg[s+1], N) for i in range(h)])
        return done, j
    def rec(t):
        if isinstance(t, int): d, j = leafc(t); return (d, False), j
        L, hl = rec(t[0]); R, hr = rec(t[1])
        tail_in = R[0] + TASK + HOP + HOP_PT * (hr - hl) + TASK + (0.0 if R[1] else LINK_W * rows * N)
        return (np.maximum(L[0], tail_in) + TASK, True), hl
    if tree == "chain":
        t = w - 1
        for j in range(w - 2, -1, -1): t = (j, t)
    elif tree == "binary":
        lvl = list(range(w))
        while len(lvl) > 1: lvl = [(lvl[j], lvl[j+1]) if j + 1 < len(lvl) else lvl[j] for j in range(0, len(lvl), 2)]
        t = lvl[0]
    else: t = tree
    return float(rec(t)[0][0].max())


def tree_str(t): return t if isinstance(t, str) else (str(t) if isinstance(t, int) else f"({tree_str(t[0])} {tree_str(t[1])})")


def compare(h, w, n, pattern, N=1, reorders=("none", "nnzsnake"), save=None, topk=4):
    """extracted top-K (re-ranked by calib2) vs the enumerated search, on the same (reordered) matrix"""
    A0 = SP.sparse_matrix(n, pattern, seed=0); rng = np.random.default_rng(1)
    X0 = rng.standard_normal(n).astype(np.float32) if N == 1 else rng.standard_normal((n, N)).astype(np.float32)
    print(f"{pattern} n={n} {h}x{w} N={N}")
    summary = []; saved = {}; pool = []        # pool: every scored design of every reorder, for the top-K shortlist
    for ro in reorders:
        A, p, q = SP.reorder(A0, ro, h, w); X = X0[q]
        enum = SP.spmv_search(h, w, A, N, ("chain", "binary"), ("auto",), (1, 2, 4), ("none",), ("uniform", "nnz"))
        eb = min(enum, key=lambda r: r["calib2"])
        cands = candidates(A, h, w, N)
        scored = []
        for ex in cands:
            c2, err, *_ = calib2_of(A, X, h, w, N, ex); scored.append((c2, err, ex))
        scored.sort(key=lambda t: t[0])
        print(f"  reorder={ro:8s}: {len(cands)} extracted candidates, calib2 best {scored[0][0]} (DP {scored[0][2]['cost']:.0f}); enumerated best {eb['calib2']} ({len(enum)} points: split={eb['split']} tree={eb['tree']} xp={eb['xp']})")
        for c2, err, ex in scored[:4]:
            print(f"      calib2 {c2:6d} DP {ex['cost']:6.0f} err {err:.1e} rows={ex['split']:7s} cbnd {ex['cbnd']} xp {ex['xp']} tree {tree_str(ex['tree'])}")
        summary.append((ro, scored[0][0], eb["calib2"]))
        for c2, err, ex in scored:
            pool.append((c2, {"reorder": ro, "rbnd": list(map(int, ex["rbnd"])), "cbnd": list(map(int, ex["cbnd"])), "xp": list(map(int, ex["xp"])),
                              "tree": ex["tree"], "calib2": c2, "dp": ex["cost"], "source": "spmv_extract"}))
        pool.append((eb["calib2"], {"reorder": ro, "rbnd": list(map(int, eb["bounds"][0])), "cbnd": list(map(int, eb["bounds"][1])), "xp": eb["xp"],
                                    "tree": eb["tree"], "split": eb["split"], "calib2": eb["calib2"], "source": "spmv_search"}))
        if save:
            import json
            best = scored[0][2]
            saved.setdefault("extracted", {})[ro] = {"reorder": ro, "rbnd": list(map(int, best["rbnd"])), "cbnd": list(map(int, best["cbnd"])), "xp": list(map(int, best["xp"])),
                                                     "tree": best["tree"], "calib2": scored[0][0], "dp": best["cost"], "source": "spmv_extract"}
            saved.setdefault("enumerated", {})[ro] = {"reorder": ro, "rbnd": list(map(int, eb["bounds"][0])), "cbnd": list(map(int, eb["bounds"][1])), "xp": eb["xp"],
                                                      "tree": eb["tree"], "split": eb["split"], "calib2": eb["calib2"], "source": "spmv_search"}
            # TOP-K (2026-12-03): the K best designs over both reorders and both sources, as design keys top:1..K
            pool.sort(key=lambda t: t[0]); top, seen = {}, set()
            for c2, d in pool:
                key = (d["reorder"], tuple(d["rbnd"]), tuple(d["cbnd"]), str(d["xp"]), str(d["tree"]))
                if key in seen: continue
                seen.add(key); top[str(len(top) + 1)] = d
                if len(top) == topk: break
            saved["top"] = top
            json.dump(saved, open(save, "w"), indent=1)
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--grid", default="8x8"); ap.add_argument("--n", type=int, default=512); ap.add_argument("--pattern", default="plaw:12"); ap.add_argument("--N", type=int, default=1)
    ap.add_argument("--topk", type=int, default=4, help="--save also writes the K best designs as top:1..K"); ap.add_argument("--save", default=None, help="write the best extracted design and the best enumerated design (per reorder) as JSON for `wc.py gen spmv --design`")
    a = ap.parse_args(); h, w = map(int, a.grid.split("x"))
    summary = compare(h, w, a.n, a.pattern, a.N, save=a.save, topk=a.topk)
