"""
Index-statement front end (docs/sparse_unified_design.md step A, 2026-11-27).

One statement replaces the per-kernel DAG constructors (sparse.spmv_dag, blockdag.gemm_dag, the GEMV builders):

    y[i] += A[i,j] * x[j]            SpMV / GEMV (dense A)
    C[i,k] += A[i,j] * B[j,k]        SpMM / GEMM
    C[i,j] += A[i,k] * B[j,k]  on S  SDDMM (output sparse on a given pattern)          -- step B
    C[i,k] += A[i,j] * B[j,k]  A, B sparse   block-level SpGEMM                        -- step B

What the front end takes (the "map" of the design doc), all static:
    cuts    {index: boundaries}            block boundaries per index (data-dependent, 19.1) -- each index becomes
                                           block indices 0..nb-1 with unequal sizes
    coords  {tensor: (row_expr, col_expr)} the block coordinates of every tensor's blocks: an index name or a constant
                                           (x[j] of SpMV lives at (0, j); P[i,j] at (i, j)); the PLACEMENT family
                                           (dataflow.placement: cyclic / blocked / mirror / ...) then maps block
                                           coordinates to PEs, exactly as for the hand-written DAGs
    reduce  {index: {"group": g, "tree": t, "partial": name, "coords": (..)}}
                                           how a reduction index is realised: its block indices are grouped (group =
                                           int xp: consecutive groups of xp blocks accumulate serially into one
                                           partial; "all": one partial = the output itself, reduction local, operands
                                           move -- the SUMMA / 2D GEMM form), the partials of the groups are reduced
                                           by `tree` (chain | binary | nested tuple) into group 0 and the result IS
                                           the output block.  A reduction index with no entry is local (group all).
    sparse  {tensor: dense ndarray}        a sparse operand given by its values: block nnz prunes the ops (a block
                                           combination with an all-zero sparse block is not generated), tile formats
                                           are chosen per block (sparse.choose_formats) and the block words follow
                                           the packed size
    kernels (stmt_key, fmt) -> op name     the tile-kernel name the back end knows (localgen / tilegen); step D makes
                                           this a generator -- here it is a table

Communication is NOT specified: blockdag.schedule derives it from the homes (owner computes: an operand whose home
is not the op's PE is cast along the row / column; partials are sent to the holder by the tree's add ops).  That is
the point: broadcast-along-the-axis-an-operand-does-not-index and reduce-along-the-axis-the-reduction-index-is-cut
are consequences of the coordinates, not properties of the kernel.

Regression (step A): the statements below must reproduce the hand-written constructors' schedules -- same ops,
same steps, same calib2 -- for SpMV (chain / binary / xp / unequal cuts), SpMM, and dense GEMM (gemm_dag, cyclic).
"""
from __future__ import annotations
import re, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler"))
import numpy as np
import blockdag as BD, dataflow as DF, sparse as SP


class Stmt:
    """out[idx] (+)= T1[idx] * T2[idx] ...   parsed into tensors with their index tuples"""
    def __init__(self, text: str):
        self.text = text.strip()
        lhs, rhs = re.split(r"\+=|=", self.text, maxsplit=1); self.accumulate = "+=" in self.text
        self.out, self.out_idx = self._term(lhs)
        self.ins = [self._term(t) for t in rhs.split("*")]
        self.indices = []
        for _, idx in [(self.out, self.out_idx)] + self.ins:
            for i in idx:
                if i not in self.indices: self.indices.append(i)
        self.reduced = [i for i in self.indices if i not in self.out_idx]
        self.key = re.sub(r"\s", "", self.text)

    @staticmethod
    def _term(t):
        m = re.match(r"\s*(\w+)\s*\[([^\]]*)\]\s*$", t)
        if not m: raise ValueError(f"bad term {t!r}")
        return m.group(1), tuple(i.strip() for i in m.group(2).split(",") if i.strip())

    def __repr__(self): return f"Stmt({self.text})"


def _nblocks(cuts, idx): return len(cuts[idx]) - 1


def build(stmt: Stmt, cuts: dict, coords: dict, place, h: int, w: int, reduce: dict = None, sparse: dict = None, kernels=None,
          N_of=None, name: str = None, formats: dict = None, generated: bool = False):
    """-> (BlockDAG g, DFSchedule S, mats, info).  `place` is a placement function block -> PE (dataflow.placement) or
    a family name.  `sparse` maps tensor names to their dense values (any tensor; a dense operand may also be given
    here to get the numpy check matrices).  kernels(stmt, fmts) -> (op name, flops factor); default table below."""
    reduce = reduce or {}; sparse = sparse or {}; formats = formats or {}     # formats: {sparse tensor: "auto" | fmt}
    if isinstance(place, str): place = DF.placement(place, h, w, max(_nblocks(cuts, i) for i in stmt.indices))
    kernels = kernels or default_kernels
    ins = stmt.ins; out, oidx = stmt.out, stmt.out_idx
    # --- reduction realisation: for every reduced index, its group function and the partial tensor
    red = {}
    for r in stmt.reduced:
        spec = reduce.get(r, {"group": "all"})
        g_ = spec.get("group", "all"); nb = _nblocks(cuts, r)
        if g_ == "all": groups = [0] * nb
        elif isinstance(g_, int): groups = [jb // g_ for jb in range(nb)]
        else: groups = list(g_)                                  # explicit group id per block index
        red[r] = {"groups": groups, "ngroups": max(groups) + 1, "tree": spec.get("tree", "chain"), "partial": spec.get("partial", "P"), "coords": spec.get("coords")}
    assert len(red) <= 1, "one reduction index per statement for now (nested reductions: step C)"
    # group coordinates: a coordinate written "j/g" is the GROUP of block j (several blocks of j share a PE: the
    # x segments / A column slabs of xp); such blocks are told apart by a name suffix = position inside the group
    gstart = {}
    for r_, d in red.items():
        gs = {}
        for jb, gid in enumerate(d["groups"]): gs.setdefault(gid, jb)
        gstart[r_] = gs
    # --- blocks: tensor (name, i, j) from coordinates; sizes per index block
    size = {i: [cuts[i][k+1] - cuts[i][k] for k in range(_nblocks(cuts, i))] for i in stmt.indices}
    def blk(tname, tidx, bi, coord):
        """block tuple of tensor tname for block-index assignment bi (dict index -> block number)"""
        c = []; suffix = ""
        for e in coord:
            if isinstance(e, int) or (isinstance(e, str) and e.lstrip("-").isdigit()): c.append(int(e))
            elif isinstance(e, str) and e.endswith("/g"):
                r_ = e[:-2]; gid = red[r_]["groups"][bi[r_]]; c.append(gid)
                pos = bi[r_] - gstart[r_][gid]; suffix = "" if pos == 0 else str(pos)
            else: c.append(bi[e])
        return (tname + suffix, c[0], c[1])
    # the output of the statement is accumulated through partials when the reduction is distributed
    r = stmt.reduced[0] if stmt.reduced else None
    if r and red[r]["ngroups"] > 1:
        pname = red[r]["partial"]; pcoord = red[r]["coords"] or coords[pname]
        pidx = tuple(oidx) + (r,)                               # partial indexed by the output indices and the group
    else: pname, pcoord, pidx = out, coords[out], tuple(oidx)
    # --- enumerate block combinations in the same order as the hand-written constructors (reduction blocks outer,
    #     then output indices) so the DAG levels, hence the steps, coincide
    g = BD.BlockDAG(name or stmt.key)
    nnz_of = {}
    def block_nnz(t, bi, tidx):
        if t not in formats: return None
        sl = tuple(slice(cuts[i][bi[i]], cuts[i][bi[i] + 1]) for i in tidx)
        return int(np.count_nonzero(sparse[t][sl]))
    ranges = {i: range(_nblocks(cuts, i)) for i in stmt.indices}
    order = ([r] if r else []) + list(oidx)
    import itertools
    inputs = set(); ops = []
    for combo in itertools.product(*[ranges[i] for i in order]):
        bi = dict(zip(order, combo))
        # the partial this combination accumulates into
        if r and red[r]["ngroups"] > 1:
            pb = dict(bi); pb[r] = gstart[r][red[r]["groups"][bi[r]]]; pblk = blk(pname, pidx, pb, pcoord)   # the partial of the group (first block of the group: no suffix)
        else: pblk = blk(pname, pidx, bi, pcoord)
        in_blks, fmts, skip = [], {}, False
        for t, tidx in ins:
            b_ = blk(t, tidx, bi, coords[t]); in_blks.append(b_)
            if t in formats:
                nz = block_nnz(t, bi, tidx); nnz_of[b_] = nz
                if nz == 0: skip = True
        inputs.add(pblk)                   # the partial / output block exists even when every product into it is pruned
        if skip: continue                  # (zero-initialised below; the reduction tree may still read it -- review 2026-11-28)
        inputs.update(in_blks)
        ops.append((bi, in_blks, pblk))
    g.input(*sorted(inputs, key=lambda b: (b[0], b[1], b[2])))
    # per-tile formats of the sparse 2-index operands (auto = cheapest modelled)
    N = N_of if N_of is not None else (size[[i for i in oidx if i != stmt.ins[0][1][0]][0]][0] if len(oidx) == 2 else 1)
    def bi_of(b_, t, tidx, coord):
        """block numbers per index from a block tuple (name may carry a segment suffix) and the coordinate expressions"""
        bi = {}; suffix = b_[0][len(t):]; pos = int(suffix) if suffix else 0
        for e, v in zip(coord, (b_[1], b_[2])):
            if isinstance(e, str) and e.endswith("/g"): bi[e[:-2]] = gstart[e[:-2]][v] + pos
            elif isinstance(e, str) and not e.lstrip("-").isdigit(): bi[e] = v
        return {i: bi.get(i, 0) for i in tidx}
    base = lambda b_: re.match(r"[A-Za-z]+", b_[0]).group(0)
    tile = {}
    for t, tidx in ins:
        if t in formats:
            for b_ in inputs:
                if base(b_) == t:
                    bi = bi_of(b_, t, tidx, coords[t])
                    tile[b_] = sparse[t][tuple(slice(cuts[i][bi[i]], cuts[i][bi[i] + 1]) for i in tidx)]
    # auto: the cheapest modelled format among those that have a kernel -- hand-written (csr/coo/ell/dia) or, with
    # generated kernels, every registered driver format (csr, coo and the agent-submitted plugins)
    import kernelgen as KG
    cands = tuple(KG.FORMATS) if generated else SP.FORMATS
    fmt_of = {b_: (formats[base(b_)] if formats[base(b_)] != "auto" else min(cands, key=lambda f: SP.tile_cycles(SP.tile_stats(tl), f, N))) for b_, tl in tile.items()}
    # generated kernels (kernelgen, step D): one Spec per distinct (statement, operand formats, output format)
    import kernelgen as KG
    specs, spec_id, stmt_n = [], {}, {}
    out_fmt = "pattern" if (out in formats and str(formats[out]).startswith("pattern")) else "dense"
    for bi, in_blks, pblk in ops:
        fm = tuple(fmt_of.get(b_, "dense") for b_ in in_blks)
        if generated:
            if fm not in spec_id:
                sp = KG.Spec(stmt.text, fm, out_fmt); spec_id[fm] = len(specs); specs.append(sp)
            sp = specs[spec_id[fm]]; opname = sp.name
            didx = stmt.ins[sp.driver][1]; nzd = nnz_of.get(in_blks[sp.driver], 1)
            flops = 2.0 * nzd * np.prod([size[i][bi[i]] for i in stmt.indices if i not in didx] or [1.0])   # per driver nonzero, the dense work
            # the kernel's N (dense row length) is per op: the output tile's columns when the free index is in the
            # output, the dense operands' row length for a dot, 1 otherwise
            if sp.free_in_out or sp.secondary is not None: stmt_n[pblk] = size[oidx[-1]][bi[oidx[-1]]]
            elif sp.dot: stmt_n[pblk] = size[sp.free][bi[sp.free]]
            else: stmt_n[pblk] = 1
        else:
            opname, flops = kernels(stmt, fm, bi, size, N)
        g.op(opname, in_blks + ([pblk] if stmt.accumulate or r else []), [pblk], flops)
    # --- the reduction tree over the partials (group 0 holds the result)
    if r and red[r]["ngroups"] > 1:
        ng = red[r]["ngroups"]; tree = red[r]["tree"]
        for ocombo in itertools.product(*[ranges[i] for i in oidx]):
            ob = dict(zip(oidx, ocombo)); words = int(np.prod([size[i][ob[i]] for i in oidx]))
            def P(gid): b_ = dict(ob); b_[r] = gstart[r][gid]; return blk(pname, pidx, b_, pcoord)
            def add(a, b): g.op("add", [P(a), P(b)], [P(a)], words)
            if tree == "chain":
                for jb in range(ng - 1, 0, -1): add(jb - 1, jb)
            elif tree == "binary":
                s = 1
                while s < ng:
                    for jb in range(0, ng, 2 * s):
                        if jb + s < ng: add(jb, jb + s)
                    s *= 2
            else:
                def emit(t):
                    if isinstance(t, int): return t
                    a, b = emit(t[0]), emit(t[1]); add(a, b); return a
                assert emit(tree) == 0
    # --- schedule hooks: words per block, packing, op cycles, zero-init of partials, numpy matrices
    pat_name = formats[out][8:] if out_fmt == "pattern" else None       # "pattern:S"
    def pattern_tile(b_):           # the pattern tile aligned with output block b_ (same coordinates)
        return tile[(pat_name,) + b_[1:]]
    def words(b_):
        if b_ in tile: return max(1, SP.tile_words(tile[b_], fmt_of[b_]))
        t = base(b_)
        if out_fmt == "pattern" and t == out: return max(1, int(np.count_nonzero(pattern_tile(b_))))
        if t == pname:        # a partial: the output's block (its reduction coordinate is a group id, not a block)
            bi = bi_of(b_, t, oidx, pcoord); return int(np.prod([size[i][bi[i]] for i in oidx]))
        tidx = _idx_of(stmt, t, pname, pidx); bi = bi_of(b_, t, tidx, coords[t])
        return int(np.prod([size[i][bi[i]] for i in tidx]))
    S = BD.schedule(g, h, w, place, 1, block_words=words, name=g.name)
    def pack(b_, data):
        if b_ in tile: return SP.pack_tile(data, fmt_of[b_])
        if out_fmt == "pattern" and base(b_) == out:
            rows_, cols_ = SP._entries(pattern_tile(b_)); return np.asarray(data)[rows_, cols_]
        return data
    S.pack = pack; S.pattern_values = (lambda b_, dense: dense[SP._entries(pattern_tile(b_))]) if out_fmt == "pattern" else None
    S.pack_expect = S.pattern_values      # expected store of a pattern output = its values in the pattern's nonzero order
    S.spmm_n = N
    # zero-initialised blocks (review 2026-11-28, second round): the partials of reduction groups >= 1 are the
    # compiler's own scratch and start at zero; the group-0 partial IS the user's output block, so with "+=" it keeps
    # the value the caller supplies in mats[out] (a "=" statement starts every output block at zero as well)
    group0 = set()
    if r and red[r]["ngroups"] > 1:
        for ocombo in itertools.product(*[ranges[i] for i in oidx]):
            ob = dict(zip(oidx, ocombo)); ob[r] = gstart[r][0]; group0.add(blk(pname, pidx, ob, pcoord))
    S.zero_init = {b_ for b_ in inputs if base(b_) == pname and (b_ not in group0 if stmt.accumulate else True)} if (r and red[r]["ngroups"] > 1) else \
                  ({b_ for b_ in inputs if base(b_) == pname} if not stmt.accumulate else set())
    # true shape of every block (variable cuts; the SpMV output blocks are 1-D): make_initial_store asks for it when
    # a zero block has to be materialised without a caller-supplied array
    def shape_of(b_):
        t = base(b_)
        for tn, tidx in ins + [(pname, pidx)]:
            if tn == t:
                bi_ = bi_of(b_, t, tidx, pcoord if t == pname else coords[t])
                dims = oidx if t == pname else tidx          # a partial has the OUTPUT's shape (its group index is a coordinate, not a dimension)
                return tuple(size[k][bi_[k]] for k in dims)
        return None
    S.shape_of = shape_of
    stats = {b_: SP.tile_stats(tl) for b_, tl in tile.items()}
    spec_of = {sp.name: sp for sp in specs}
    def op_cycles(opn, ins_, outs_, pe=None):
        if opn in spec_of:
            sp = spec_of[opn]; drv = ins_[sp.driver]
            sec = stats.get(ins_[sp.secondary]) if sp.secondary is not None else None
            return sp.cycles(stats[drv], N, sec)
        if opn.startswith("spmv_") or opn.startswith("spmm_"): return SP.tile_cycles(stats[ins_[0]], opn[5:], N)
        if opn.startswith("sddmm_"):                       # per output nonzero a dot of length kb
            st = stats[ins_[2]]; kb = tile[ins_[0]].shape[1] if ins_[0] in tile else words(ins_[0]) // st["rows"]
            return st["nnz"] * (SP.SDDMM_SETUP_PER_NZ + SP.SDDMM_PER_ELEM * kb)
        if opn.startswith("spgemm_"):                      # per (a_rc, b_c.) scatter: sum over A's nonzeros of B's row nnz
            pa = tile[ins_[0]] != 0; pb = tile[ins_[1]] != 0
            return float((pa.astype(np.int64) @ pb.astype(np.int64)).sum()) * SP.SPGEMM_PER_MAC
        return None
    S.op_cycles = op_cycles; S.tile_stats = stats
    S.stmt_kernels = specs; S.stmt_kernel_of = {sp.name: k for k, sp in enumerate(specs)}; S.stmt_n_of = stmt_n
    # numpy semantics of every op of this statement: einsum over the tiles' own index letters (tiles are stored in
    # their index order, whatever their coordinates), accumulated into the output
    letters = {i: chr(ord("a") + k) for k, i in enumerate(stmt.indices)}
    sub = ",".join("".join(letters[i] for i in tidx) for _, tidx in ins) + "->" + "".join(letters[i] for i in oidx)
    def sem(*vals):
        *ins_v, out_v = vals
        return out_v + np.einsum(sub, *ins_v).astype(np.float32)
    S.stmt_ops = {o.name: sem for o in g.ops if o.name != "add"}
    mats = {}
    names = {base(b_) : set() for b_ in inputs}
    for b_ in inputs: names[base(b_)].add(b_[0])
    for t, tidx in ins + [(pname, pidx)]:
        if t == pname:        # default: zero output blocks of the true shape; a caller with an initial output overrides mats[out]
            mats[t] = (lambda t: lambda i, j: np.zeros(tuple(size[k][v] for k, v in bi_of((t, i, j), t, oidx, pcoord).items()), np.float32))(t)
        elif t in sparse:
            for nm in names.get(t, {t}):      # one entry per segment name (A, A1, ..): the stores are keyed by block name
                mats[nm] = (lambda nm, t, tidx: lambda i, j: _slice(sparse[t], cuts, tidx, bi_of((nm, i, j), t, tidx, coords[t])))(nm, t, tidx)
    info = {"ops": len(g.ops), "pruned": sum(1 for v in nnz_of.values() if v == 0), "fmts": fmt_of, "partial": pname, "N": N, "kernels": [sp.name for sp in specs]}
    return g, S, mats, info


def _idx_of(stmt, t, pname, pidx):
    if t == pname: return pidx
    for n, idx in stmt.ins + [(stmt.out, stmt.out_idx)]:
        if n == t: return idx
    raise KeyError(t)


def _slice(M, cuts, tidx, bi):
    sl = tuple(slice(cuts[i][bi[i]], cuts[i][bi[i] + 1]) for i in tidx)
    return M[sl]


def default_kernels(stmt, fmts, bi, size, N):
    """op name + flops for the back end's existing kernels (step D replaces this table by a generator)"""
    k = stmt.key
    if k in ("y[i]+=A[i,j]*x[j]", "P[i,j]+=A[i,j]*x[j]"):
        f = fmts[0]
        if f == "dense": return "gemv_add", 2.0 * size["i"][bi["i"]] * size["j"][bi["j"]]
        return "spmv_" + f, 2.0 * size["i"][bi["i"]] * size["j"][bi["j"]]
    flops = 2.0 * np.prod([size[i][bi[i]] for i in stmt.indices])
    if k in ("C[i,k]+=A[i,j]*B[j,k]", "C[i,j]+=A[i,k]*B[k,j]"):
        fa, fb = fmts[0], fmts[1]
        if fa == "dense" and fb == "dense": return "gemm_add", flops
        if fb == "dense": return "spmm_" + fa, flops
        return f"spgemm_{fa}_{fb}", flops                       # both sparse: block-level SpGEMM (step B; kernel = step D)
    if k == "C[i,j]+=A[i,k]*B[j,k]*S[i,j]":                      # SDDMM: S is the output pattern as a mask operand
        return "sddmm_" + fmts[2], flops
    raise ValueError(f"no kernel table entry for {k}")


# ------------------------------------------------------------------------------------------------ regression
def spmv_from_stmt(h, w, A, X, N=1, tree="chain", xp=1, bounds=None, place="cyclic", generated=False, fmt="auto"):
    """SpMV / SpMM as one statement with the SpMV conventions of sparse.spmv_dag: x_j at (0, j), partials at (i, j)
    grouped by xp, reduced into column 0"""
    n, m = A.shape; rbnd, cbnd = bounds or SP.partition(A, h, w, "uniform")
    xps = list(xp) if isinstance(xp, (list, tuple)) else [xp] * w
    # the reduction index j is cut at the x segments: block jb belongs to PE column g; group ids per block
    jcuts = [0]; groups = []
    for jc in range(w):
        for s in range(xps[jc]):
            jcuts.append(cbnd[jc] + (cbnd[jc+1] - cbnd[jc]) * (s + 1) // xps[jc]); groups.append(jc)
    stmt = Stmt("y[i] += A[i,j] * x[j]" if N == 1 else "C[i,k] += A[i,j] * B[j,k]")
    cuts = {"i": list(rbnd), "j": jcuts}
    if N > 1: cuts["k"] = [0, N]
    coords = {"A": ("i", "j/g"), "x": (0, "j/g"), "B": (0, "j/g"), "y": ("i", 0), "C": ("i", 0), "P": ("i", "j/g")}
    # x / B / A blocks are per segment (block j) but live at their GROUP's PE column (suffix A1, x1, .. inside a group)
    red = {"j": {"group": groups, "tree": tree, "partial": "P", "coords": ("i", "j/g")}}
    sparse = {"A": A, "x": X, "B": X}
    g, S, mats, info = build(stmt, cuts, coords, place, h, w, red, sparse, N_of=N, formats={"A": fmt}, generated=generated, name=f"spm{'v' if N == 1 else 'm'} {h}x{w} {tree if isinstance(tree, str) else 'tree'}" + (f" xp{max(xps)}" if max(xps) > 1 else ""))
    # block names of x / A per segment must match sparse.spmv_dag (A, A1, .. / x, x1, ..) for identical packages:
    # here they are per block index j; the schedule is the same, the names differ -- compared on steps / calib2
    return g, S, mats, info


def gemm_from_stmt(h, w, nb, b, place="cyclic"):
    stmt = Stmt("C[i,j] += A[i,k] * B[k,j]")
    cuts = {i: [k * b for k in range(nb + 1)] for i in "ijk"}
    coords = {"A": ("i", "k"), "B": ("k", "j"), "C": ("i", "j")}
    return build(stmt, cuts, coords, place, h, w, {"k": {"group": "all"}}, {}, name="gemm")


# ------------------------------------------------------------------------------------------------ step B: new statements
def sddmm_demo(h=8, w=8, n=512, K=64, pattern="plaw:12"):
    """SDDMM  C[i,j] += A[i,k] * B[j,k] * S[i,j]: the output pattern S is a mask operand; blocks of S with no nonzero
    prune the op (output-side pruning falls out of operand pruning).  Two mappings of the same statement."""
    import make_initial_store as MIS
    Sm = (SP.sparse_matrix(n, pattern, seed=0) != 0).astype(np.float32); rng = np.random.default_rng(2)
    A = rng.standard_normal((n, K)).astype(np.float32); B = rng.standard_normal((n, K)).astype(np.float32)
    ref = (A @ B.T) * Sm
    stmt = Stmt("C[i,j] += A[i,k] * B[j,k] * S[i,j]")
    rb, cb = SP.partition(Sm, h, w, "uniform")
    cuts = {"i": rb, "j": cb, "k": [0, K]}
    out = []
    for nm, coords in (("A row-cast from (i,0), B column-cast from (0,j)", {"A": ("i", 0), "B": (0, "j"), "S": ("i", "j"), "C": ("i", "j")}),
                       ("A row-cast, B at (j,0): row j then column (anchor relay)", {"A": ("i", 0), "B": ("j", 0), "S": ("i", "j"), "C": ("i", "j")})):
        g, S, mats, info = build(stmt, cuts, coords, "cyclic", h, w, {"k": {"group": "all"}}, {"A": A, "B": B, "S": Sm}, formats={"S": "csr"}, name="sddmm")
        mats["C"] = lambda i, j: np.zeros((rb[i+1] - rb[i], cb[j+1] - cb[j]), np.float32)
        ok, why = S.verify(); assert ok, why
        v = MIS.run_numpy(S, mats)
        err = max(float(np.abs(v[("C", i, j)] - ref[rb[i]:rb[i+1], cb[j]:cb[j+1]]).max()) for i in range(h) for j in range(w) if ("C", i, j) in v)
        out.append((nm, len(g.ops), info["pruned"], len(S.steps), _calib2(S), err))
    return out


def spgemm_demo(h=8, w=8, n=512, pattern="plaw:12"):
    """block-level SpGEMM  C[i,k] += A[i,j] * B[j,k], A and B sparse: an op exists only where BOTH blocks have
    nonzeros (the block pattern of C = S_A . S_B is what the DAG computes statically); C blocks are dense
    accumulators.  SUMMA form (C stationary), uniform vs nnz-weighted cuts."""
    import make_initial_store as MIS
    A = SP.sparse_matrix(n, pattern, seed=0); B = SP.sparse_matrix(n, pattern, seed=3); ref = A @ B
    stmt = Stmt("C[i,k] += A[i,j] * B[j,k]")
    coords = {"A": ("i", "j"), "B": ("j", "k"), "C": ("i", "k")}
    out = []
    for nm, split in (("uniform cuts", "uniform"), ("nnz cuts on i (rows of A) and k (cols of B)", "nnz")):
        rb = SP.partition(A, h, w, split)[0]; kb = SP.partition(B, h, w, split)[1]; jb = SP.partition(A, h, w, "uniform")[1]
        cuts = {"i": rb, "j": jb, "k": kb}
        g, S, mats, info = build(stmt, cuts, coords, "cyclic", h, w, {"j": {"group": "all"}}, {"A": A, "B": B}, formats={"A": "auto", "B": "auto"}, name="spgemm")
        mats["C"] = lambda i, k: np.zeros((rb[i+1] - rb[i], kb[k+1] - kb[k]), np.float32)
        ok, why = S.verify(); assert ok, why
        v = MIS.run_numpy(S, mats)
        err = max(float(np.abs(v[("C", i, k)] - ref[rb[i]:rb[i+1], kb[k]:kb[k+1]]).max()) for i in range(h) for k in range(w) if ("C", i, k) in v)
        out.append((nm, len(g.ops), info["pruned"], len(S.steps), _calib2(S), err))
    return out


def build_package(S, mats, want, out, arch="hw", mode="segments", n=0, kind="stmt", plugin=None):
    """generic lean carrier + generated kernels (kernelgen) -> package dir; executor + lint check.
    plugin: a driver-format submission file, copied into the package as format_plugin.py so the checker can rebuild
    the kernels' semantics in another process."""
    import gen_lean, make_initial_store as MIS, check_package as CP, shutil
    extra = lambda o, tables, stores, info: MIS.write_stores(S, mats, want, o, 1, kind)
    # batch-2b bug #9: "hw" reached gen_lean unmapped, so the stmt packages carried the sim dialect (.fabric_color on
    # fabin DSDs) and the SDDMM / SpGEMM first packages failed to compile on the hardware stack.
    arch = {"hw": "wse3-hw", "sim": "wse3-sim-1.4"}.get(arch, arch)
    gen_lean.build(S, out, arch, kind, n, mode=mode, extra=extra)
    if plugin: shutil.copy(plugin, f"{out}/format_plugin.py")
    json.dump({"kernels": [sp.to_json() for sp in getattr(S, "stmt_kernels", [])], "calib2": _calib2(S), "steps": len(S.steps)}, open(f"{out}/stmt.json", "w"), indent=1)
    return CP.check(out, S.h, S.w)


def _calib2(S):
    import cost_dag as CD
    return round(CD.simulate(S, 5, 0.5, 5, relay=False, HOP_PT=1, contention=True, SEG=40))


def regress(verbose=True):
    import make_initial_store as MIS
    n, h, w = 512, 8, 8; rng = np.random.default_rng(1)
    A = SP.sparse_matrix(n, "plaw:12", seed=0); X = rng.standard_normal(n).astype(np.float32); X8 = rng.standard_normal((n, 8)).astype(np.float32)
    rows = []
    for N, XX in ((1, X), (8, X8)):
        for tree, xp, split in (("chain", 1, "uniform"), ("binary", 1, "uniform"), ("chain", 2, "nnz"), ("binary", [1, 2, 1, 4, 1, 1, 2, 1], "nnz"), (((0, 1), ((2, 3), (4, (5, (6, 7))))), 2, "nnz")):
            bounds = SP.partition(A, h, w, split)
            tiles = {(i, j): A[bounds[0][i]:bounds[0][i+1], bounds[1][j]:bounds[1][j+1]] for i in range(h) for j in range(w)}
            fmts = SP.choose_formats(h, w, tiles, N, "auto")
            g0 = SP.spmv_dag(h, w, A, N, tree, fmts, xp, bounds); S0, m0 = SP.spmv_schedule(g0, h, w, A, XX)
            g1, S1, m1, info = spmv_from_stmt(h, w, A, XX, N, tree, xp, bounds)
            ok0, _ = S0.verify(); ok1, why = S1.verify(); assert ok0 and ok1, why
            v0 = MIS.run_numpy(S0, m0); v1 = MIS.run_numpy(S1, m1)
            ref = (A.astype(np.float64) @ XX.astype(np.float64)).astype(np.float32)
            e0 = max(float(np.abs(v0[("P", i, 0)] - ref[bounds[0][i]:bounds[0][i+1]]).max()) for i in range(h))
            e1 = max(float(np.abs(v1[("P", i, 0)] - ref[bounds[0][i]:bounds[0][i+1]]).max()) for i in range(h))
            c0, c1 = _calib2(S0), _calib2(S1)
            rows.append((f"N={N} {tree if isinstance(tree, str) else 'tree'} xp={xp} {split}", len(S0.steps), len(S1.steps), len(g0.ops), len(g1.ops), c0, c1, e0, e1))
    # dense GEMM: blockdag.gemm_dag vs the statement
    nb, b = 8, 8
    g0 = BD.gemm_dag(nb, nb, nb, b); S0 = BD.schedule(g0, 4, 4, DF.cyclic_home(4, 4), b)
    g1, S1, m1, info = gemm_from_stmt(4, 4, nb, b)
    Am, Bm = rng.standard_normal((nb*b, nb*b)).astype(np.float32), rng.standard_normal((nb*b, nb*b)).astype(np.float32)
    bo = lambda M: (lambda i, j: M[i*b:(i+1)*b, j*b:(j+1)*b])
    mats = {"A": bo(Am), "B": bo(Bm), "C": lambda i, j: np.zeros((b, b), np.float32)}
    v0 = MIS.run_numpy(S0, mats); v1 = MIS.run_numpy(S1, mats); ref = Am @ Bm
    e0 = max(float(np.abs(v0[("C", i, j)] - ref[i*b:(i+1)*b, j*b:(j+1)*b]).max()) for i in range(nb) for j in range(nb))
    e1 = max(float(np.abs(v1[("C", i, j)] - ref[i*b:(i+1)*b, j*b:(j+1)*b]).max()) for i in range(nb) for j in range(nb))
    S0.block_words = lambda blk: b * b; S1.block_words = lambda blk: b * b
    rows.append(("GEMM 4x4 nb=8 b=8 cyclic (gemm_dag)", len(S0.steps), len(S1.steps), len(g0.ops), len(g1.ops), _calib2(S0), _calib2(S1), e0, e1))
    bad = 0
    if verbose: print(f"{'case':44s} {'steps':>11s} {'ops':>11s} {'calib2':>15s} {'err':>18s}")
    for name, s0, s1, o0, o1, c0, c1, e0, e1 in rows:
        same = s0 == s1 and o0 == o1 and c0 == c1; bad += not same or e1 > 1e-4
        if verbose: print(f"{name:44s} {s0:5d}/{s1:<5d} {o0:5d}/{o1:<5d} {c0:7d}/{c1:<7d} {e0:.1e}/{e1:.1e}  {'same' if same else 'DIFF'}")
    return bad == 0, rows


def gen_cli(argv):
    """python tensor_stmt.py gen --what spmv|spmm|sddmm|spgemm --grid 8x8 --n 512 --pattern plaw:12 --N 8 --K 64 --tree binary --xp 1 --split nnz --format auto --out DIR"""
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--what", required=True); ap.add_argument("--grid", default="8x8"); ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--pattern", default="plaw:12"); ap.add_argument("--N", type=int, default=8); ap.add_argument("--K", type=int, default=64); ap.add_argument("--tree", default="binary")
    ap.add_argument("--xp", type=int, default=1); ap.add_argument("--split", default="nnz"); ap.add_argument("--format", default="auto"); ap.add_argument("--arch", default="hw"); ap.add_argument("--out", required=True)
    ap.add_argument("--plugin", default=None, help="a driver-format submission (agent/formats/*.py) to register before building; copied into the package")
    a = ap.parse_args(argv); h, w = map(int, a.grid.split("x")); n = a.n; rng = np.random.default_rng(1)
    if a.plugin:
        import kernelgen as KG; KG.load_plugin(a.plugin)
    A = SP.sparse_matrix(n, a.pattern, seed=0)
    if a.what in ("spmv", "spmm"):
        N = 1 if a.what == "spmv" else a.N; XX = rng.standard_normal(n).astype(np.float32) if N == 1 else rng.standard_normal((n, N)).astype(np.float32)
        bounds = SP.partition(A, h, w, a.split); g, S, m, info = spmv_from_stmt(h, w, A, XX, N, a.tree, a.xp, bounds, generated=True, fmt=a.format)
        ref = A @ XX; rb = bounds[0]; want = lambda blk: (ref[rb[blk[1]]:rb[blk[1]+1]] if blk[0] == "P" and blk[2] == 0 else None)
    elif a.what == "sddmm":
        K = a.K; Sm = (A != 0).astype(np.float32); Ad = rng.standard_normal((n, K)).astype(np.float32); Bd = rng.standard_normal((n, K)).astype(np.float32); ref = (Ad @ Bd.T) * Sm
        rb, cb = SP.partition(Sm, h, w, "uniform"); cuts = {"i": rb, "j": cb, "k": [0, K]}
        g, S, m, info = build(Stmt("C[i,j] += A[i,k] * B[j,k] * S[i,j]"), cuts, {"A": ("i", 0), "B": (0, "j"), "S": ("i", "j"), "C": ("i", "j")}, "cyclic", h, w, {"k": {"group": "all"}},
                              {"A": Ad, "B": Bd, "S": Sm}, N_of=K, formats={"S": "csr", "C": "pattern:S"}, generated=True, name="sddmm")
        m["C"] = lambda i, j: np.zeros((rb[i+1] - rb[i], cb[j+1] - cb[j]), np.float32)
        want = lambda blk: (ref[rb[blk[1]]:rb[blk[1]+1], cb[blk[2]]:cb[blk[2]+1]] if blk[0] == "C" else None)
    elif a.what == "spgemm":
        B = SP.sparse_matrix(n, a.pattern, seed=3); ref = A @ B
        rb = SP.partition(A, h, w, a.split)[0]; kb = SP.partition(B, h, w, a.split)[1]; jb = SP.partition(A, h, w, "uniform")[1]; cuts = {"i": rb, "j": jb, "k": kb}
        g, S, m, info = build(Stmt("C[i,k] += A[i,j] * B[j,k]"), cuts, {"A": ("i", "j"), "B": ("j", "k"), "C": ("i", "k")}, "cyclic", h, w, {"j": {"group": "all"}},
                              {"A": A, "B": B}, formats={"A": "csr", "B": "csr"}, generated=True, name="spgemm")
        m["C"] = lambda i, k: np.zeros((rb[i+1] - rb[i], kb[k+1] - kb[k]), np.float32)
        want = lambda blk: (ref[rb[blk[1]]:rb[blk[1]+1], kb[blk[2]]:kb[blk[2]+1]] if blk[0] == "C" else None)
    else: raise SystemExit(f"unknown --what {a.what}")
    print(f"{a.what} {a.grid} n={n} {a.pattern}: kernels {info['kernels']}, ops {info['ops']} (pruned {info['pruned']}), steps {len(S.steps)}, calib2 {_calib2(S)}")
    err = build_package(S, m, want, a.out, arch=a.arch, n=n, kind=a.what, plugin=a.plugin)
    print(f"package {a.out}: executor max abs err {err:.2e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "gen": gen_cli(sys.argv[2:]); sys.exit(0)
    ok, rows = regress()
    print("statement front end reproduces the hand-written constructors" if ok else "MISMATCH")
    print("\nstep B -- statements with no hand-written constructor (numpy-verified; cost constants are placeholders):")
    for nm, ops, pruned, steps, c2, err in sddmm_demo(): print(f"  SDDMM  {nm:60s} ops {ops:4d} (pruned {pruned:3d}) steps {steps:3d} calib2 {c2:7d} err {err:.1e}")
    for pat in ("plaw:12", "eband:3"):
        for nm, ops, pruned, steps, c2, err in spgemm_demo(pattern=pat): print(f"  SpGEMM {pat:8s} {nm:51s} ops {ops:4d} (pruned {pruned:3d}) steps {steps:3d} calib2 {c2:7d} err {err:.1e}")
