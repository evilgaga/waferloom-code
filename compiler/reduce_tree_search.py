import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""The reduction-tree search, shared by every kernel that reduces partials along a line of PEs (2026-12-01).

Until batch5 the driver lived in gemv_tree_search.py and built a GEMV schedule per candidate; the tree SPACE
(reduce_tree.Node, the bracketings R12 puts in one e-class) was shared by GEMV, SpMV, the cross-layer reduce of
3D / 2.5D GEMM and the Schur accumulation of 2.5D Cholesky, but only GEMV searched it.  Now the driver takes the
caller's cost function:

    search(P, cost_of_tree, B, exhaustive=False, local_iters=4000, seed=0, splits=(1,), feasible=None)

cost_of_tree(tree) plugs the candidate into the caller's own schedule and returns its model cycles (math.inf for
an infeasible tree); `tree` is a reduce_tree.Node, or a reduce_tree.SplitTree when splits holds k > 1 (R13: the
reduced vector cut into k segments, each with its own tree, all running at once; k = 2 contains the MeshGEMV
double tree).  Modes: the named families; exhaustive over all interval trees (P <= 8, k = 1) and over all
mirrored doubles (k = 2); simulated annealing from the four best named trees otherwise.
Returns (best_name, best_tree, best_cost, rows) with rows = {family name: cost}.
"""
import sys, math, random, time
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import reduce_tree as RT

MAX_Q = 6   # input/output queues 2..7 on wse3: a holder may receive from <= 6 distinct sources (segment lowering)


def queue_feasible(tree) -> bool:
    fanin = {}
    for nd in tree.internal_nodes():
        for c in nd.children:
            if c.holder != nd.holder: fanin[nd.holder] = fanin.get(nd.holder, 0) + 1
    return max(fanin.values(), default=0) <= MAX_Q


def mixed_radix(P, lo=0):
    """balanced trees with a different radix per level: every radix sequence (2..8 each) whose product covers P"""
    out = {}
    def build(lo, hi, rad):
        n = hi - lo + 1
        if not rad or n == 1: return RT.leaf(lo) if n == 1 else RT.kary(lo, hi, n, "mid")
        r = rad[0]; sz = math.ceil(n / r)
        ch = [build(a, min(a + sz - 1, hi), rad[1:]) for a in range(lo, hi + 1, sz)]
        return RT.node(ch, len(ch) // 2)
    def seqs(n, pre):
        if n <= 1: yield pre; return
        for r in range(2, min(8, n) + 1):
            yield from seqs(math.ceil(n / r), pre + (r,))
    for s in set(seqs(P, ())):
        if len(s) <= 4: out[f"mixed{s}"] = build(lo, lo + P - 1, list(s))
    return out


def named_families(P, B):
    fam = {"chain(mid)": RT.chain(0, P - 1, P // 2), "chain(end)": RT.chain(0, P - 1, 0)}
    for g in (2, 4, 8, 16, 32, 64):
        if P % g == 0 and P // g >= 2: fam[f"twolevel(g={g})"] = RT.twolevel(P, g)
    for pl in ("left", "mid"): fam[f"binary({pl})"] = RT.binary(0, P - 1, pl)
    for K in (3, 4, 8, 16):
        if K < P: fam[f"kary(K={K})"] = RT.kary(0, P - 1, K)
    if P <= 64: fam["hpdc_preorder"] = RT.hpdc_preorder(P, B)
    # SC26 poster families (Pasqualoni/Canini/De Sensi): Bine on a line, unbalanced binary, two-phase variants
    fam["bine_line"] = RT.bine_line(0, P - 1)
    for fr in (0.25, 0.375): fam[f"unbalanced({fr})"] = RT.unbalanced(0, P - 1, fr, "mid")
    for g in (2, 4):
        if P % g == 0 and P // g >= 2:
            for inner, outer in (("binary", "binary"), ("chain", "binary"), ("binary", "chain"), ("bine", "bine")):
                fam[f"twophase(g={g},{inner},{outer})"] = RT.twophase(P, g, inner, outer)
    return fam


def split_families(fam, k):
    """k-segment candidates from the named trees: every tree doubled with its mirror (the MeshGEMV shape), and
    every tree repeated k times (same direction, only the payload per message shrinks)"""
    out = {}
    for name, t in fam.items():
        if k == 2: out[f"double[{name}]"] = RT.double(t)
        out[f"same{k}[{name}]"] = RT.split([t] * k)
    return out


def mutate(t, rng):
    if isinstance(t, RT.SplitTree):
        i = rng.randrange(t.k); trees = list(t.trees); trees[i] = RT.mutate(trees[i], rng); return RT.split(trees)
    return RT.mutate(t, rng)


TOPK = 4          # every search keeps its K best distinct trees in TOP (2026-12-03: the top-K shortlist measured on CS-3)
TOP = []


def search(P, cost_of_tree, B=None, exhaustive=False, local_iters=4000, seed=0, splits=(1,), feasible=None, verbose=True):
    feas = feasible or queue_feasible
    import heapq, json as _json
    seen_top = {}; heap = []                             # max-heap on cost (negated) of the K best distinct trees
    def cost(t):
        v = cost_of_tree(t) if feas(t) else math.inf
        if math.isfinite(v):
            key = _json.dumps(tree_json(t), sort_keys=True)     # only an identical tree is a duplicate
            if key in seen_top and v < seen_top[key][0]: seen_top[key] = (v, t)
            elif key not in seen_top and (len(heap) < TOPK or v < -heap[0][0]):
                seen_top[key] = (v, t); heapq.heappush(heap, (-v, key))
                if len(heap) > TOPK: _, k_ = heapq.heappop(heap); seen_top.pop(k_, None)
        return v
    base = named_families(P, B if B is not None else 1)
    if P > 16: base.update(mixed_radix(P))
    fam = {}
    for k in splits: fam.update(base if k == 1 else split_families(base, k))
    rows = {name: cost(t) for name, t in fam.items()}
    best_name = min(rows, key=rows.get); best_t, best_c = fam[best_name], rows[best_name]
    if exhaustive:
        for k in splits:
            t0 = time.time(); cnt = 0
            for t in RT.all_interval_trees(0, P - 1):
                cand = t if k == 1 else RT.double(t) if k == 2 else RT.split([t] * k)
                cnt += 1; v = cost(cand)
                if v < best_c - 1e-9: best_c, best_t, best_name = v, cand, f"exhaustive(k={k})"
            if verbose: print(f"  exhaustive k={k}: {cnt} trees in {time.time() - t0:.0f}s")
    rng = random.Random(seed)
    seeds = sorted(rows, key=rows.get)[:4]                   # anneal from the four best named candidates
    for sname in seeds:
        cur, cur_c = fam[sname], rows[sname]
        if not math.isfinite(cur_c): continue
        T0 = 0.05 * cur_c
        for it in range(local_iters):
            cand = mutate(cur, rng); v = cost(cand)
            temp = T0 * (1 - it / local_iters) + 1e-9
            if v < cur_c or rng.random() < math.exp(-(v - cur_c) / temp):
                cur, cur_c = cand, v
                if v < best_c - 1e-9: best_c, best_t, best_name = v, cand, f"local search from {sname} (iter {it})"
    TOP[:] = sorted(((seen_top[k][0], seen_top[k][1]) for _, k in heap), key=lambda x: x[0])
    return best_name, best_t, best_c, rows


def tree_json(t):
    if isinstance(t, RT.SplitTree): return {"split": [tree_json(x) for x in t.trees]}
    return {"holder": t.holder, "lo": t.lo, "hi": t.hi, "children": [tree_json(c) for c in t.children]}


def tree_from_json(d):
    if "split" in d: return RT.split([tree_from_json(x) for x in d["split"]])
    if not d["children"]: return RT.leaf(d["holder"])
    ch = [tree_from_json(c) for c in d["children"]]
    return RT.node(ch, [c.holder for c in ch].index(d["holder"]))
