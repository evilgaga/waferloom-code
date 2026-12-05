"""
sparse.py -- the block-sparse layer (candidate extension, 2026-11-26).

The pipeline is static block dataflow: block equations -> block DAG -> placement/schedule -> cost -> code.  General
sparse matrices break that (the DAG depends on the data).  The entry point that keeps everything downstream
unchanged is BLOCK sparsity: the same block DAG, pruned by the structural non-zero pattern of the blocks, so that
  * an update whose A or B operand is a structurally-zero block is dropped (C is unchanged),
  * a solve whose right-hand-side block is zero is dropped (its result is a zero block),
  * fill-in is found by running the DAG symbolically on the pattern (block symbolic factorisation),
and the pruned DAG goes through blockdag.schedule / cost_dag / the emitters exactly like a dense one.  Zero blocks
that a surviving op still reads (an initially-zero C, a zero right-hand side) stay as zero-initialised blocks.

    pattern = block_pattern(A, b)                     # from a matrix (numpy / scipy.sparse)
    pattern = banded(nb, bw) | random_blocks(nb, density, seed)
    g2, nz = prune(g, pattern_by_name)                # pattern_by_name: {"A": set of (i, j)}
    python sparse.py --alg chol --n 128 --pattern band:2 --grid 8x8 --blocks 8,16 --place cyclic,mirror_band

Search dimensions this exposes: block size b against the pattern (smaller b prunes more, costs more per block),
placement (irregular work per block row -> balance), and the usual layering.  What it does NOT do: intra-block
sparsity (a non-zero block is a dense tile), data-dependent message lengths, pivoting.
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler"))
import numpy as np
import blockdag as BD, dataflow as DF

# per op: the positions of the inputs whose structural zero makes the op a no-op (output unchanged / zero)
SKIP_IF_ZERO = {"gemm": (0, 1), "syrk": (0, 1), "gemm_add": (0, 1), "gemm_sub": (0, 1), "gemm_nt": (0, 1),
                "trsm": (1,), "trsmrt": (1,), "trsm_lu": (1,), "trsm_ru": (1,), "add": (1,)}


# ----------------------------------------------------------------------------------------------- patterns
def block_pattern(A, b, tol=0.0):
    """set of (i, j) block indices with any |entry| > tol (dense numpy or scipy.sparse)"""
    try:
        import scipy.sparse as sp
        if sp.issparse(A):
            A = A.tocoo(); keep = np.abs(A.data) > tol
            return {(int(r) // b, int(c) // b) for r, c in zip(A.row[keep], A.col[keep])}
    except ImportError: pass
    A = np.asarray(A); nb_r, nb_c = A.shape[0] // b, A.shape[1] // b
    return {(i, j) for i in range(nb_r) for j in range(nb_c) if np.abs(A[i*b:(i+1)*b, j*b:(j+1)*b]).max() > tol}


def banded(nb, bw):
    """block-banded: |i - j| <= bw"""
    return {(i, j) for i in range(nb) for j in range(nb) if abs(i - j) <= bw}


def random_blocks(nb, density, seed=0, symmetric=False, diag=True):
    rng = np.random.default_rng(seed)
    P = {(i, j) for i in range(nb) for j in range(nb) if rng.random() < density}
    if symmetric: P |= {(j, i) for (i, j) in P}
    if diag: P |= {(i, i) for i in range(nb)}
    return P


def parse_pattern(spec, nb):
    """band:<bw> | random:<density>[:seed] | mtx:<file> (Matrix Market, needs scipy) -> set of (i, j)"""
    kind, *rest = spec.split(":")
    if kind == "band": return banded(nb, int(rest[0]))
    if kind == "random": return random_blocks(nb, float(rest[0]), int(rest[1]) if len(rest) > 1 else 0, symmetric=True)
    if kind == "dense": return {(i, j) for i in range(nb) for j in range(nb)}
    raise ValueError(spec)


# ----------------------------------------------------------------------------------------------- pruning
def prune(g: BD.BlockDAG, pattern: dict):
    """pattern: matrix name -> set of (i, j) of structurally NON-ZERO input blocks (names not listed: all non-zero).
    Returns (pruned BlockDAG, nonzero block set incl. fill-in, zero blocks that survivors still read)."""
    nz = set()
    for blk in g.inputs:
        nm = blk[0]
        if nm not in pattern or (blk[1], blk[2]) in pattern[nm]: nz.add(blk)
    kept = []
    for o in g.ops:
        skip = any(o.ins[p] not in nz for p in SKIP_IF_ZERO.get(o.name, ()) if p < len(o.ins))
        if skip: continue
        kept.append(o)
        for x in o.outs: nz.add(x)                      # produced from non-zero operands: structurally non-zero (fill-in)
    g2 = BD.BlockDAG(g.name + "_bsp")
    read_zero = set()
    needed = set()
    for o in kept:
        for x in o.ins:
            if x in g.inputs: needed.add(x)
    g2.input(*needed)
    for o in kept: g2.op(o.name, o.ins, o.outs, o.flops)
    read_zero = {x for x in needed if x not in nz}
    g2.zero_blocks = read_zero; g2.nonzero = nz; g2.dropped = len(g.ops) - len(kept)
    return g2, nz, read_zero


def sparse_mats(alg, n, b, pattern, rng):
    """test matrices with the pattern imposed (block-zero outside it); SPD for chol via A = G G^T + n I restricted
    to the pattern's symmetric closure then re-symmetrised -- the band/random patterns given here are symmetric."""
    import layering as LY
    m = LY._mats(alg, n, b, rng)
    nb = n // b
    def mask(name):
        base = m[name]
        def f(i, j):
            if (i, j) in pattern or name not in ("A", "L", "B_sp"): return base(i, j)
            return np.zeros((b, b), np.float32)
        return f
    out = dict(m)
    if alg in ("chol", "lu"):
        # build the full matrix, mask, and (chol) make it SPD again: A <- M + n I keeps the pattern
        A = np.block([[m["A"](i, j) if (alg == "lu" or j <= i) else m["A"](j, i).T for j in range(nb)] for i in range(nb)])
        M = np.zeros_like(A)
        for (i, j) in pattern: M[i*b:(i+1)*b, j*b:(j+1)*b] = A[i*b:(i+1)*b, j*b:(j+1)*b]
        if alg == "chol": M = 0.5 * (M + M.T) + n * np.eye(n, dtype=np.float32) * 0  # pattern symmetric; diagonal dominance already in _mats
        out["A"] = lambda i, j: M[i*b:(i+1)*b, j*b:(j+1)*b]
    elif alg == "gemm":
        out["A"] = mask("A")
    return out


def evaluate(alg, g2, h, w, b, place, mats, ref=None):
    import cost_dag as CD, make_initial_store as MIS, layering as LY, collections
    S = BD.schedule(g2, h, w, place, b, name=g2.name); ok, why = S.verify(); assert ok, why
    S.zero_init = set(getattr(g2, "zero_blocks", set()))
    BD.tiles_for(S, LY.KERNELS[alg], b)
    cost = CD.simulate(S, 5, 0.5, 5, relay=False, HOP_PT=1, contention=True, SEG=40)
    mc, words = BD.comm_volume(S)
    fl = collections.Counter()
    for st in S.steps:
        for pe, lst in st.ops.items():
            for nm, f, ins, outs in lst: fl[pe] += f
    bal = (sum(fl.values()) / (h * w * max(fl.values()))) if fl else 0
    err = None
    if ref is not None:
        val = MIS.run_numpy(S, mats)
        err = max((float(np.abs(val[k] - ref[k]).max()) for k in ref if k in val), default=0.0)
    return {"ops": len(g2.ops), "dropped": getattr(g2, "dropped", 0), "steps": len(S.steps), "multicasts": mc, "dest_words": words, "calib2": round(cost),
            "pes_used": len(fl), "balance": round(bal, 2), "err": err}, S


def dense_reference(alg, nb, b, h, w, mats):
    """the dense schedule run on the SAME (sparse) matrix: the answer every pruned variant must reproduce"""
    import layering as LY, make_initial_store as MIS
    g = LY.DAGS[alg](nb, b); S = BD.schedule(g, h, w, DF.cyclic_home(h, w), b); BD.tiles_for(S, LY.KERNELS[alg], b)
    val = MIS.run_numpy(S, mats)
    return {k: v for k, v in val.items() if not k[0].startswith("P")}


def search(alg, n, blocks, h, w, pattern_spec, places=("cyclic",), check=True):
    import layering as LY
    rows = []
    for b in blocks:
        if n % b: continue
        nb = n // b; pat = parse_pattern(pattern_spec, nb)
        if alg == "chol": pat = {(i, j) for (i, j) in pat if j <= i}
        rng = np.random.default_rng(0); mats = sparse_mats(alg, n, b, pat, rng)
        g = LY.DAGS[alg](nb, b); g2, nz, rz = prune(g, {"A": pat})
        ref = dense_reference(alg, nb, b, h, w, mats) if check else None
        # dense DAG on the same matrix, for the "how much did pruning buy" column
        for pk in places:
            place = DF.placement(pk, h, w, nb)
            r0, _ = evaluate(alg, g, h, w, b, place, mats, None); r0["pruned"] = False
            r, _ = evaluate(alg, g2, h, w, b, place, mats, ref); r["pruned"] = True
            for rr in (r0, r): rr.update({"b": b, "place": pk, "nnz_blocks": len(pat), "fill_blocks": len([x for x in nz if x[0] in ("L", "A", "U") and (x[1], x[2]) not in pat])})
            rows += [r0, r]
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--alg", default="chol"); ap.add_argument("--n", type=int, default=128); ap.add_argument("--grid", default="8x8")
    ap.add_argument("--blocks", default="8,16"); ap.add_argument("--pattern", default="band:2"); ap.add_argument("--place", default="cyclic,mirror_band"); ap.add_argument("--out", default=None)
    a = ap.parse_args(); h, w = map(int, a.grid.split("x"))
    rows = search(a.alg, a.n, [int(x) for x in a.blocks.split(",")], h, w, a.pattern, a.place.split(","))
    print(f"{a.alg} n={a.n} {a.grid} pattern {a.pattern}: calib2 cost model, err = pruned vs dense schedule on the same matrix")
    print(f"{'b':>3s} {'place':11s} {'pruned':6s} {'ops':>5s} {'drop':>5s} {'steps':>5s} {'mcast':>6s} {'dwords':>7s} {'PEs':>5s} {'bal':>5s} {'calib2':>8s} {'err':>8s}")
    for r in rows:
        print(f"{r['b']:3d} {r['place']:11s} {str(r['pruned']):6s} {r['ops']:5d} {r['dropped']:5d} {r['steps']:5d} {r['multicasts']:6d} {r['dest_words']:7d} {r['pes_used']:5d} {r['balance']:5.2f} {r['calib2']:8d} {('%.1e' % r['err']) if r['err'] is not None else '-':>8s}")
    if a.out: json.dump(rows, open(a.out, "w"), indent=1)


# =============================================================================================== SpMV / SpMM (sparse tiles)
# tile FORMAT is a search dimension of the block-kernel layer: csr / coo / ell / dia, chosen per matrix or per tile
# ("auto" = the format with the smallest modelled cost on that tile; CereSpMM picks one format per matrix with a
# decision tree over four pattern statistics -- here the cost model does the choice, with the same statistics printed).
# Calibrated on CS-3 2026-11-28 (batch 2b, 10 SpMV/SpMM packages; experiments/fit_sparse.py), after the cost_dag review
# fixes of the same day (shared multicast links charged once, SEG after arrival): the lean DAG model with these
# constants is within 0.98-1.08x of silicon for 8 of the 10; the two pipelined-operand packages (xp=2 / xp=4) stay
# ~1.4x under-predicted, see README_experiments §30 / §31.
# Pre-calibration values (7 / 8 / 6 / 4 / 8 / 2) were 4-5x optimistic for the scalar kernels, 1.4x for dia.
SPMV_CYC_PER_NZ = 37.5     # csr/ell scalar kernel: per stored entry (indexed loads, fma, loop; was 7)
SPMV_COO_PER_NZ = 52.0     # coo: plus the row-index load and the scatter store per entry (was 8)
SPMM_CYC_PER_NZ = 54.0     # vector kernels: per stored entry, DSD setup + increment; plus N cycles of fmacs (was 6)
SPMV_ROW = 21.0            # per row (csr/ell): row-pointer reads, accumulator load/store (was 4)
DIA_SETUP = 13.2           # dia: per diagonal, four DSD builds (was 8)
DIA_VEC = 3.3              # dia spmv: two vector ops per element (fmuls + fadds) (was 2)
SDDMM_SETUP_PER_NZ = 8.0   # sddmm: per output nonzero, one DSD dot-product setup           -- placeholder, to calibrate
SDDMM_PER_ELEM = 25.6      # sddmm: per element of the dot.  Fit 2026-12-03 on the two CS-3 SDDMM points (batch11: n=256, K=64, plaw12 166,126 /
                           # d05 154,609; the generated statement kernel runs the dot as a scalar loop); was 1.0, a 14x underestimate
SPGEMM_PER_MAC = 8.0       # block spgemm: per (a_rc, b_c.) scalar scatter-accumulate         -- placeholder, to calibrate
FORMATS = ("csr", "coo", "ell", "dia")
PLUGIN_FORMATS = {}        # name -> kernelgen.DriverFormat registered by kernelgen.register_format (agent submissions)
def all_formats(): return tuple(FORMATS) + tuple(PLUGIN_FORMATS)


def _entries(tile):
    rows, cols = np.nonzero(tile); order = np.lexsort((cols, rows)); return rows[order], cols[order]


def pack_tile(tile: np.ndarray, fmt: str) -> np.ndarray:
    """dense tile -> packed f32 (integers exact as f32 below 2^24); layouts in localgen.csr_kernels"""
    if fmt in PLUGIN_FORMATS: return np.asarray(PLUGIN_FORMATS[fmt].pack(tile), np.float32)
    nr, nc = tile.shape; rows, cols = _entries(tile); vals = tile[rows, cols]
    if fmt == "csr":
        rowptr = np.zeros(nr + 1, np.int64); np.add.at(rowptr, rows + 1, 1); rowptr = np.cumsum(rowptr)
        return np.concatenate([[nr, len(rows)], rowptr, cols, vals]).astype(np.float32)
    if fmt == "coo":
        return np.concatenate([[len(rows)], rows, cols, vals]).astype(np.float32)
    if fmt == "ell":
        L = int(np.bincount(rows, minlength=nr).max()) if len(rows) else 0
        ci = np.zeros((nr, L), np.int64); va = np.zeros((nr, L), np.float32); fill = np.zeros(nr, np.int64)
        for r, c, v in zip(rows, cols, vals): ci[r, fill[r]] = c; va[r, fill[r]] = v; fill[r] += 1
        return np.concatenate([[nr, L], ci.ravel(), va.ravel()]).astype(np.float32)
    if fmt == "dia":
        offs = sorted(set((cols - rows).tolist())); va = np.zeros((len(offs), nr), np.float32)
        idx = {o: k for k, o in enumerate(offs)}
        for r, c, v in zip(rows, cols, vals): va[idx[c - r], r] = v
        return np.concatenate([[nr, nc, len(offs)], offs, va.ravel(), np.zeros(nr)]).astype(np.float32)
    raise ValueError(fmt)


def tile_stats(tile):
    nr, nc = tile.shape; rows, cols = _entries(tile); nnz = len(rows)
    rl = np.bincount(rows, minlength=nr) if nnz else np.zeros(nr)
    nd = len(set((cols - rows).tolist())) if nnz else 0
    return {"nnz": nnz, "rows": nr, "cols": nc, "avg_row": nnz / nr, "cv_row": float(rl.std() / rl.mean()) if nnz else 0.0,
            "L": int(rl.max()) if nnz else 0, "ndiag": nd, "dia_pad": (nd * nr / nnz) if nnz else 0.0, "ell_pad": (nr * int(rl.max()) / nnz) if nnz else 0.0}


def tile_cycles(st, fmt, N):
    """modelled cycles of one tile op by format (constants above; the stored-entry counts include the padding)"""
    nnz, nr = st["nnz"], st["rows"]
    if nnz == 0: return 0.0
    if fmt in PLUGIN_FORMATS:
        F = PLUGIN_FORMATS[fmt]; stored = F.stored(st)
        return stored * (F.per_nnz() if N == 1 else SPMM_CYC_PER_NZ + N) + nr * F.per_row()
    if fmt == "csr": return nnz * (SPMV_CYC_PER_NZ if N == 1 else SPMM_CYC_PER_NZ + N) + nr * SPMV_ROW
    if fmt == "coo": return nnz * (SPMV_COO_PER_NZ if N == 1 else SPMM_CYC_PER_NZ + 1 + N)
    if fmt == "ell": return nr * st["L"] * (SPMV_CYC_PER_NZ if N == 1 else SPMM_CYC_PER_NZ + N) + nr * SPMV_ROW
    if fmt == "dia": return st["ndiag"] * (DIA_SETUP + (DIA_VEC * nr if N == 1 else nr * (N + 4)))
    raise ValueError(fmt)


def tile_words(tile, fmt):
    return int(pack_tile(tile, fmt).size)


def csr_pack(tile): return pack_tile(tile, "csr")
def csr_words(tile): return tile_words(tile, "csr")


def read_mtx(path):
    """Matrix Market coordinate file -> dense float32 (no scipy needed): real / integer / pattern, general / symmetric /
    skew-symmetric; pattern entries get value 1"""
    with open(path) as f:
        head = f.readline().lower().split(); field, sym = head[3], head[4]
        line = f.readline()
        while line.startswith("%"): line = f.readline()
        m, n_, nnz = map(int, line.split()); A = np.zeros((m, n_), np.float32)
        for _ in range(nnz):
            t = f.readline().split(); i, j = int(t[0]) - 1, int(t[1]) - 1; v = 1.0 if field == "pattern" else float(t[2])
            A[i, j] = v
            if i != j and sym == "symmetric": A[j, i] = v
            elif i != j and sym == "skew-symmetric": A[j, i] = -v
    return A


def sparse_matrix(n, pattern_spec, b_hint=8, seed=0):
    """a test matrix for SpMV/SpMM: random values on a block pattern (band / random) at block granularity b_hint,
    element-wise random (elem:<density>), banded at element level (eband:<half width>), a mix (mix:<density>:<half
    width>), power-law row degrees with preferential column attachment (plaw:<avg nnz per row>[:alpha]), or the entries
    of a Matrix Market file (mtx:<file>, needs scipy)"""
    rng = np.random.default_rng(seed)
    if pattern_spec.startswith("mtx:"):
        return read_mtx(pattern_spec[4:])
    kind, *rest = pattern_spec.split(":")
    A = np.zeros((n, n), np.float32)
    if kind == "plaw":
        # power-law row degrees (graph-like matrices): row i has ~ avg * zipf-shaped nnz, columns preferentially attached
        avg = float(rest[0]); alpha = float(rest[1]) if len(rest) > 1 else 1.5
        deg = (rng.pareto(alpha, n) + 1) ; deg = np.minimum(np.round(deg * avg / deg.mean()).astype(int), n - 1)
        wts = (rng.pareto(alpha, n) + 1); wts /= wts.sum()
        for i in range(n):
            cols = rng.choice(n, size=max(1, deg[i]), replace=False, p=wts); A[i, cols] = rng.standard_normal(len(cols)).astype(np.float32)
        A[np.arange(n), np.arange(n)] = rng.standard_normal(n).astype(np.float32) + 4
        return A
    if kind in ("elem", "mix"):
        dens = float(rest[0]); M = rng.random((n, n)) < dens; A[M] = rng.standard_normal(M.sum()).astype(np.float32)
        A[np.arange(n), np.arange(n)] = rng.standard_normal(n).astype(np.float32) + 4
    if kind in ("eband", "mix"):
        hw_ = int(rest[-1])
        for d in range(-hw_, hw_ + 1):
            idx = np.arange(max(0, -d), min(n, n - d)); A[idx, idx + d] = rng.standard_normal(len(idx)).astype(np.float32)
    if kind in ("elem", "eband", "mix"): return A
    nb = n // b_hint; pat = parse_pattern(pattern_spec, nb)
    for (i, j) in pat: A[i*b_hint:(i+1)*b_hint, j*b_hint:(j+1)*b_hint] = rng.standard_normal((b_hint, b_hint)).astype(np.float32)
    return A


def choose_formats(h, w, tiles, N, fmt="auto"):
    """per-tile format: a fixed name, or 'auto' = argmin of the modelled tile cycles"""
    return {key: fmt for key in tiles}        # "auto" is resolved per slab inside spmv_dag (2026-11-28)


def _seg(s): return "" if s == 0 else str(s)   # block-name suffix per x segment: A, A1, A2.. / x, x1, x2..


# ---- preprocessing dimensions: reorder (row/column permutation) and split (block boundaries) ----
REORDERS = ("none", "rcm", "nnzsnake")
SPLITS = ("uniform", "nnz")


def reorder(A, kind, h=1, w=1):
    """row permutation p and column permutation q applied before tiling: A' = A[p][:, q], so y' = A' x[q] = (A x)[p].
    none: identity.  rcm: reverse Cuthill-McKee on the pattern of A + A^T (scipy), p = q -- bandwidth reduction (the
    structural reorder the official spmv-hypersparse README suggests).  nnzsnake: rows sorted by nnz and dealt to the
    h row blocks in snake order, columns likewise into w blocks, so every uniform-size block gets a similar nnz
    (load balance without changing block sizes; the dealt rows keep their relative order inside a block)."""
    n, m = A.shape
    if kind == "none": return A, np.arange(n), np.arange(m)
    if kind == "rcm":
        import scipy.sparse as sp, scipy.sparse.csgraph as cg
        p = np.asarray(cg.reverse_cuthill_mckee(sp.csr_matrix((A != 0) | (A.T != 0)), symmetric_mode=True))
        return A[p][:, p], p, p
    if kind == "nnzsnake":
        def deal(nnz_per, k):
            order = np.argsort(-nnz_per, kind="stable"); groups = [[] for _ in range(k)]
            for t, idx in enumerate(order):
                r = t % (2 * k); groups[r if r < k else 2 * k - 1 - r].append(int(idx))
            return np.array([i for grp in groups for i in sorted(grp)]), [len(grp) for grp in groups]
        p, _ = deal(np.count_nonzero(A, axis=1), h); q, _ = deal(np.count_nonzero(A, axis=0), w)
        return A[p][:, q], p, q
    raise ValueError(kind)


def partition(A, h, w, split="uniform"):
    """block boundaries (rbnd[0..h], cbnd[0..w]): uniform = equal sizes; nnz = greedy equal-nnz cut of the row nnz
    profile and of the column nnz profile (the official util/analyze.cpp idea: tiles of unequal size, similar work).
    Every block keeps at least one row/column; the nnz cut is rounded so no block is empty."""
    n, m = A.shape
    def cut(profile, k):
        L = len(profile)
        if split == "uniform": return [L * i // k for i in range(k + 1)]
        cum = np.concatenate([[0], np.cumsum(profile, dtype=np.float64)]); total = cum[-1]
        bnd = [0]
        for i in range(1, k):
            t = int(np.searchsorted(cum, total * i / k)); t = min(max(t, bnd[-1] + 1), L - (k - i)); bnd.append(t)
        bnd.append(L); return bnd
    return cut(np.count_nonzero(A, axis=1), h), cut(np.count_nonzero(A, axis=0), w)


def spmv_dag(h, w, A, N=1, tree="chain", fmts=None, xp=1, bounds=None):
    """y = A x (N = 1) or Y = A X (N columns) on an h x w grid: PE (i, j) owns tile A_ij (rows rbnd[i]..rbnd[i+1],
    cols cbnd[j]..cbnd[j+1]; uniform b x b unless `bounds` from partition()), x_j (the rows of X for block column j)
    lives at (0, j) and is cast down the column, the partial P_ij = A_ij x_j is reduced along row i into P_i0 by
    `tree` (chain: right to left; binary: pairwise with stride 1, 2, 4..).  fmts: {(i, j): format} per tile.
    xp: x pipelining (the official spmv-hypersparse "train"): x_j is cast in xp column segments x_j, x1_j, .., and
    A_ij is stored as xp column slabs A_ij, A1_ij, ..; segment s of the product (A^s_ij x^s_j, accumulated into P_ij)
    needs only segment s of x, so a PE computes on the segments already landed while the later ones are still in
    flight.  xp = 1 is the one-shot cast."""
    n, m = A.shape
    rbnd, cbnd = bounds or partition(A, h, w, "uniform")
    xps = list(xp) if isinstance(xp, (list, tuple)) else [xp] * w          # per PE column (the extractor may differ per column)
    xpmax = max(xps)
    assert all(cbnd[j+1] - cbnd[j] >= xps[j] for j in range(w)), f"column block narrower than its xp"
    # segment s of column block j: columns sbnd[j][s] .. sbnd[j][s+1]
    sbnd = {j: [cbnd[j] + (cbnd[j+1] - cbnd[j]) * s // xps[j] for s in range(xps[j] + 1)] for j in range(w)}
    tname = tree if isinstance(tree, str) else "tree"
    g = BD.BlockDAG(f"spm{'v' if N == 1 else 'm'} {h}x{w} {tname}" + (f" xp{xpmax}" if xpmax > 1 else ""))
    g.input(*[("A" + _seg(s), i, j) for j in range(w) for s in range(xps[j]) for i in range(h)],
            *[("x" + _seg(s), 0, j) for j in range(w) for s in range(xps[j])], *[("P", i, j) for i in range(h) for j in range(w)])
    nnz = {(i, j): int(np.count_nonzero(A[rbnd[i]:rbnd[i+1], cbnd[j]:cbnd[j+1]])) for i in range(h) for j in range(w)}
    nnz_seg = {(s, i, j): int(np.count_nonzero(A[rbnd[i]:rbnd[i+1], sbnd[j][s]:sbnd[j][s+1]])) for j in range(w) for s in range(xps[j]) for i in range(h)}
    fmts = fmts or {k: "csr" for k in nnz}
    # per-SLAB format (2026-11-28): with xp > 1 a tile is stored as xp column slabs, each packed and priced on its own;
    # "auto" is resolved here per slab (the statement front end does the same), a fixed name applies to every slab
    fmt_slab = {}
    for j in range(w):
        for s in range(xps[j]):
            for i in range(h):
                f = fmts[(i, j)]
                if f == "auto":
                    st = tile_stats(A[rbnd[i]:rbnd[i+1], sbnd[j][s]:sbnd[j][s+1]]) if nnz_seg[(s, i, j)] else None
                    f = min(all_formats(), key=lambda ff: tile_cycles(st, ff, N)) if st else "csr"
                fmt_slab[(s, i, j)] = f
    fmts = {(i, j): fmt_slab[(0, i, j)] for i in range(h) for j in range(w)}
    for s in range(xpmax):
        for i in range(h):
            for j in range(w):
                if s < xps[j] and nnz_seg[(s, i, j)]:
                    g.op(("spmv_" if N == 1 else "spmm_") + fmt_slab[(s, i, j)], [("A" + _seg(s), i, j), ("x" + _seg(s), 0, j), ("P", i, j)], [("P", i, j)], 2.0 * nnz_seg[(s, i, j)] * N)
    for i in range(h):
        nr = rbnd[i+1] - rbnd[i]
        if tree == "chain":
            for j in range(w - 1, 0, -1): g.op("add", [("P", i, j - 1), ("P", i, j)], [("P", i, j - 1)], nr * N)
        elif tree == "binary":
            s = 1
            while s < w:
                for j in range(0, w, 2 * s):
                    if j + s < w: g.op("add", [("P", i, j), ("P", i, j + s)], [("P", i, j)], nr * N)
                s *= 2
        elif hasattr(tree, "internal_nodes"):
            # a reduce_tree.Node over the PE columns 0..w-1 (the shared tree search, 2026-12-01): every internal node
            # adds its non-holder children into its holder, by height; the root's holder must be column 0 (the home of P)
            assert tree.lo == 0 and tree.hi == w - 1 and tree.holder == 0, "the tree must cover the columns and end in column 0"
            for nd in sorted(tree.internal_nodes(), key=lambda n: n.height()):
                for c in nd.children:
                    if c.holder != nd.holder: g.op("add", [("P", i, nd.holder), ("P", i, c.holder)], [("P", i, nd.holder)], nr * N)
        else:
            # explicit tree: nested tuples of PE columns, (L, R) = add R's partial into L's holder (the leftmost column of L)
            def emit(t):
                if isinstance(t, int): return t
                a, b = emit(t[0]), emit(t[1]); g.op("add", [("P", i, a), ("P", i, b)], [("P", i, a)], nr * N); return a
            assert emit(tree) == 0, "the explicit tree must accumulate into column 0"
    g.nnz = nnz; g.nnz_seg = nnz_seg; g.N, g.xp = N, xps; g.fmts = fmts; g.fmt_slab = fmt_slab; g.rbnd, g.cbnd, g.sbnd = rbnd, cbnd, sbnd
    g.rb, g.cb = n // h, m // w     # nominal (uniform) sizes, kept for callers that only need the order of magnitude
    return g


def spmv_schedule(g, h, w, A, X):
    """schedule + the sparse-specific hooks: packed words per tile (by its format), zero-init partials, pack(), op cycles.
    With xp > 1 the tiles are the column slabs A^s_ij and x comes in xp segments; block sizes follow g.rbnd / g.cbnd."""
    N, xps, rbnd, sbnd = g.N, g.xp, g.rbnd, g.sbnd; xp = max(xps)
    seg_of = lambda name: 0 if len(name) == 1 else int(name[1:])
    tiles = {(s, i, j): A[rbnd[i]:rbnd[i+1], sbnd[j][s]:sbnd[j][s+1]] for j in range(w) for s in range(xps[j]) for i in range(h)}
    stats = {k: tile_stats(t) for k, t in tiles.items()}
    def words(blk):
        if blk[0][0] == "A": return max(1, tile_words(tiles[(seg_of(blk[0]), blk[1], blk[2])], g.fmt_slab[(seg_of(blk[0]), blk[1], blk[2])]))
        if blk[0][0] == "x": s, j = seg_of(blk[0]), blk[2]; return (sbnd[j][s+1] - sbnd[j][s]) * N
        return (rbnd[blk[1]+1] - rbnd[blk[1]]) * N
    place = lambda blk: (0 if blk[0][0] == "x" else blk[1], blk[2])
    S = BD.schedule(g, h, w, place, 1, block_words=words, name=g.name)
    S.zero_init = {("P", i, j) for i in range(h) for j in range(w)}
    S.pack = lambda blk, data: pack_tile(data, g.fmt_slab[(seg_of(blk[0]), blk[1], blk[2])]) if blk[0][0] == "A" else data
    S.spmm_n = N
    def op_cycles(name, ins, outs, pe=None):
        if name.startswith("spmv_") or name.startswith("spmm_"):
            return tile_cycles(stats[(seg_of(ins[0][0]), ins[0][1], ins[0][2])], name[5:], N)
        return None
    S.op_cycles = op_cycles
    mats = {"P": lambda i, j: np.zeros((rbnd[i+1] - rbnd[i],) if N == 1 else (rbnd[i+1] - rbnd[i], N), np.float32)}
    for s in range(xp):
        mats["A" + _seg(s)] = (lambda s: lambda i, j: tiles[(s, i, j)])(s)
        mats["x" + _seg(s)] = (lambda s: lambda i, j: X[sbnd[j][s]:sbnd[j][s+1]] if N == 1 else X[sbnd[j][s]:sbnd[j][s+1], :])(s)
    S.tile_stats = stats; S.tile_slabs = tiles
    S.tile_stats_full = {(i, j): tile_stats(A[rbnd[i]:rbnd[i+1], g.cbnd[j]:g.cbnd[j+1]]) for i in range(h) for j in range(w)}
    return S, mats


def spmv_search(h, w, A, N=1, trees=("chain", "binary"), formats=("csr", "coo", "ell", "dia", "auto"), xps=(1,), reorders=("none",), splits=("uniform",)):
    """the SpMV/SpMM search: reorder x split x format x tree x xp.  Each row carries the schedule, the (reordered,
    partitioned) matrix and the permutations, so a package can be built from it directly."""
    import cost_dag as CD, make_initial_store as MIS
    n = A.shape[0]; rng = np.random.default_rng(1)
    X0 = rng.standard_normal(n).astype(np.float32) if N == 1 else rng.standard_normal((n, N)).astype(np.float32)
    rows = []
    for ro in reorders:
        Ar, p, q = reorder(A, ro, h, w); X = X0[q]
        ref = (Ar.astype(np.float64) @ X.astype(np.float64)).astype(np.float32)     # = (A X0)[p]
        for split in splits:
            bounds = partition(Ar, h, w, split); rbnd, cbnd = bounds
            tiles = {(i, j): Ar[rbnd[i]:rbnd[i+1], cbnd[j]:cbnd[j+1]] for i in range(h) for j in range(w)}
            for fmt in formats:
                fmts = choose_formats(h, w, tiles, N, fmt)
                for tree, xp in [(t, x) for t in trees for x in xps]:
                    if tree == "search":
                        # the shared reduction-tree search (reduce_tree_search, 2026-12-01) with this row's reorder, split,
                        # format and xp fixed: the cost of a tree is the calib2 model of the whole SpMV with that tree
                        import reduce_tree_search as RS
                        def tree_cost(tr, fmts=fmts, xp=xp, bounds=bounds):
                            if tr.holder != 0: return float("inf")
                            g_ = spmv_dag(h, w, Ar, N, tr, fmts, xp, bounds); S_, _ = spmv_schedule(g_, h, w, Ar, X)
                            return CD.predict(S_)        # the one model (2026-12-03; was calib2)
                        # every evaluation simulates the whole SpMV (~0.1 s), so the search runs the named families
                        # plus a short anneal, not the 328,010-tree exhaustive pass GEMV can afford
                        tname, tree, _, _ = RS.search(w, tree_cost, exhaustive=False, local_iters=60, verbose=False)
                    g = spmv_dag(h, w, Ar, N, tree, fmts, xp, bounds); S, mats = spmv_schedule(g, h, w, Ar, X)
                    ok, why = S.verify(); assert ok, why
                    val = MIS.run_numpy(S, mats)
                    err = max(float(np.abs(val[("P", i, 0)] - ref[rbnd[i]:rbnd[i+1]]).max()) for i in range(h))
                    cost = CD.predict(S)        # the one model (2026-12-03; was calib2); the result key "calib2" is kept for the readers
                    nzs = list(g.nnz.values()); mc, words = BD.comm_volume(S)
                    tw = sum(max(1, tile_words(t, g.fmt_slab[k])) for k, t in S.tile_slabs.items())
                    worst = max(sum(tile_cycles(S.tile_stats[(s2, i, j)], g.fmt_slab[(s2, i, j)], N) for s2 in range(g.xp[j])) for (i, j) in tiles)
                    mix = {f: sum(1 for k in g.fmts if g.fmts[k] == f and g.nnz[k]) for f in FORMATS}
                    rows.append({"reorder": ro, "split": split, "format": fmt, "mix": mix, "tree": tree if isinstance(tree, str) else tree.bracketing(), "tree_obj": tree, "xp": xp, "N": N, "nnz": int(sum(nzs)), "nnz_max_tile": max(nzs),
                                 "nnz_balance": round(sum(nzs) / (h * w * max(nzs)), 2), "tile_words_total": tw, "worst_tile_cycles": round(worst), "steps": len(S.steps),
                                 "multicasts": mc, "dest_words": words, "calib2": round(cost), "err": err,
                                 "S": S, "mats": mats, "g": g, "ref": ref, "A": Ar, "perm": (p, q), "bounds": bounds})
    return rows


def build_spmv_design(h, w, A, N, design, arch, out, mode="segments", fmt="auto", dtype="f32"):
    """package from an EXPLICIT design (the extractor's output, spmv_extract.py --save): design = {reorder, rbnd, cbnd,
    xp (per PE column), tree (nested tuple of PE columns, JSON lists accepted)}.  Same package layout as build_spmv."""
    import gen_lean, make_initial_store as MIS, cost_dag as CD
    def tup(t): return tuple(tup(x) for x in t) if isinstance(t, (list, tuple)) else t
    ro = design.get("reorder", "none"); Ar, p, q = reorder(A, ro, h, w)
    n = A.shape[0]; rng = np.random.default_rng(1)
    X0 = rng.standard_normal(n).astype(np.float32) if N == 1 else rng.standard_normal((n, N)).astype(np.float32); X = X0[q]
    ref = (Ar.astype(np.float64) @ X.astype(np.float64)).astype(np.float32)
    rbnd, cbnd = list(map(int, design["rbnd"])), list(map(int, design["cbnd"]))
    tiles = {(i, j): Ar[rbnd[i]:rbnd[i+1], cbnd[j]:cbnd[j+1]] for i in range(h) for j in range(w)}
    fmts = choose_formats(h, w, tiles, N, fmt)
    xp = design.get("xp", 1); xp = list(map(int, xp)) if isinstance(xp, (list, tuple)) else int(xp)
    g = spmv_dag(h, w, Ar, N, tup(design["tree"]), fmts, xp, (rbnd, cbnd)); S, mats = spmv_schedule(g, h, w, Ar, X)
    ok, why = S.verify(); assert ok, why
    val = MIS.run_numpy(S, mats); err = max(float(np.abs(val[("P", i, 0)] - ref[rbnd[i]:rbnd[i+1]]).max()) for i in range(h))
    calib2 = round(CD.predict(S))   # the one model (2026-12-03); key name kept
    want = lambda blk: (ref[rbnd[blk[1]]:rbnd[blk[1]+1]] if blk[0] == "P" and blk[2] == 0 else None)
    extra = lambda o, tables, stores, info: MIS.write_stores(S, mats, want, o, 1, "spmv")
    gen_lean.build(S, out, arch, "spmv", n, mode=mode, extra=extra, dtype=dtype)
    nzs = list(g.nnz.values())
    json.dump({"nnz": int(sum(nzs)), "nnz_max_tile": max(nzs), "nnz_balance": round(sum(nzs) / (h * w * max(nzs)), 2), "N": N, "tree": str(tup(design["tree"])),
               "xp": xp, "format": fmt, "format_mix": {f: sum(1 for k in g.fmts if g.fmts[k] == f and g.nnz[k]) for f in FORMATS}, "reorder": ro, "split": "design",
               "row_bounds": rbnd, "col_bounds": cbnd, "calib2": calib2, "numpy_err": err, "grid": [h, w], "n": n, "features": matrix_features(A),
               "design_source": design.get("source", "spmv_extract")}, open(f"{out}/sparse.json", "w"), indent=1)
    np.save(f"{out}/perm_rows.npy", p); np.save(f"{out}/perm_cols.npy", q)
    import check_package as CP
    return CP.check(out, h, w)


def matrix_features(A):
    """CereSpMM's four selector statistics on the whole matrix (extract_features.py: average row length, CV of row
    lengths, share of nnz on the diagonals that carry most of them, DIA padding ratio) -- printed next to the cost
    model's own per-tile choice"""
    rows, cols = np.nonzero(A); n = A.shape[0]; nnz = len(rows)
    rl = np.bincount(rows, minlength=n); d = cols - rows; cnt = np.bincount(d - d.min())
    top = np.sort(cnt)[::-1]; k = int((top.cumsum() < 0.9 * nnz).sum()) + 1
    return {"nnz": int(nnz), "average": nnz / n, "CV": float(rl.std() / rl.mean()), "diags_for_90pct": k, "dia_ratio": float(top[:k].sum() / nnz), "dia_pad": (len(cnt) * n) / nnz}


def build_spmv(h, w, A, N, tree, arch, out, mode="segments", fmt="auto", xp=1, reorder_kind="none", split="uniform", dtype="f32"):
    """package: generic lean carrier with the sparse tile kernels (localgen), initial store holds the packed tiles.
    With a reorder the package computes on the permuted matrix; sparse.json records the permutations' hashes and
    the block boundaries so the host side can map y back ((A x)[p])."""
    import gen_lean, make_initial_store as MIS
    r = spmv_search(h, w, A, N, (tree,), (fmt,), (xp,), (reorder_kind,), (split,))[0]; S, mats, g, ref = r["S"], r["mats"], r["g"], r["ref"]
    rbnd = g.rbnd
    want = lambda blk: (ref[rbnd[blk[1]]:rbnd[blk[1]+1]] if blk[0] == "P" and blk[2] == 0 else None)
    extra = lambda o, tables, stores, info: MIS.write_stores(S, mats, want, o, 1, "spmv")
    gen_lean.build(S, out, arch, "spmv", A.shape[0], mode=mode, extra=extra, dtype=dtype)   # f16: the kernel library is the f32 text with f16 builtins (localgen); packed indices stay exact in f16 up to 2048
    p, q = r["perm"]
    json.dump({"nnz": r["nnz"], "nnz_max_tile": r["nnz_max_tile"], "nnz_balance": r["nnz_balance"], "N": N, "tree": tree, "xp": xp, "format": fmt, "format_mix": r["mix"],
               "reorder": reorder_kind, "split": split, "row_bounds": list(map(int, rbnd)), "col_bounds": list(map(int, g.cbnd)),
               "calib2": r["calib2"], "grid": [h, w], "n": A.shape[0], "features": matrix_features(A)}, open(f"{out}/sparse.json", "w"), indent=1)
    np.save(f"{out}/perm_rows.npy", p); np.save(f"{out}/perm_cols.npy", q)
    import check_package as CP
    return CP.check(out, h, w)
