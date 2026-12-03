"""
Reduction trees as SEARCHABLE objects (replaces the fixed `strategy` enumeration in dataflow.gemv).

A reduction of P partial sums held by the P PEs of one line (a column or a row) is two decisions:

  algorithm layer  -- the BRACKETING of the sum  s = p_0 + p_1 + ... + p_{P-1}
                      (an n-ary tree whose leaves are the partials; associativity + commutativity of +
                      make every bracketing the same algorithm: this is the e-class, the tree is the member)
  mapping layer    -- the PLACEMENT: which PE holds the result of every internal node.  A node's holder is
                      the holder of one of its children (the result stays where the last add happened), so
                      the placement is a choice of "which child is the accumulator" at every node.

Lowering to the dataflow IR (dataflow.DFSchedule) is mechanical: for every internal node, every non-holder
child sends its partial to the holder (a 1-D multicast along the line with one destination) and the holder
adds; nodes are scheduled by height so dependencies are respected.  The same DFSchedule then goes through the
existing verifier, the cost models (DFSchedule.cost / cost_calibrated / cost_dag) and the code generators
(expand_df -> emit_interp / emit_df_unrolled); nothing downstream knows what a tree is.

Shapes are restricted to INTERVAL trees (every node covers a contiguous range of the line) so that routes
never cross and every send is a straight line segment.

Families provided (generators of trees over an interval):
  chain(root)            bidirectional chain toward `root`          (WaferLLM MeshGEMV with groups = 1)
  twolevel(g, ...)       g chained groups, then the group roots chained to the column root  (WaferLLM two-tree)
  binary(place)          balanced halving; place = 'left' | 'right' | 'mid' picks the accumulator child
  kary(K, place)         balanced K-ary
  hpdc_preorder(B)       the optimal pre-order tree of Luczynski et al. HPDC'24 Sec 5.5 (root at one end),
                         recovered from collectives._E_auto by argmin bookkeeping
  all_interval_trees(P)  exhaustive enumeration of (shape, placement) for small P
  mutate(tree)           random local change (for local search at large P)
  -- the families of the SC26 poster "Exploring Tree-Based Approaches for Collective Communications on Cerebras
     WSE-3" (Pasqualoni, Canini, De Sensi), added 2026-11-24 so the same machine run compares them with the search:
  bine_line(lo, hi)      Bine tree (De Sensi et al. SC'25) ported to a LINE: two half trees whose roots are adjacent
                         at the shared boundary (the ring's distance-shortening mirror step), each half a binomial
                         tree rooted at that boundary.  (The ring version is not an interval tree on a line.)
  unbalanced(lo, hi, frac, place)   binary tree splitting every interval at `frac` instead of the middle
  twophase(P, g, inner, outer, place)  g groups reduced with family `inner` (chain | binary | bine), the group
                         results reduced with family `outer`; twolevel() is twophase(.., chain, chain)
"""
from __future__ import annotations
import math, random, itertools
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Iterator, Dict
from functools import lru_cache

import dataflow as DF


# ----------------------------------------------------------------------------------------------- the object
@dataclass(frozen=True)
class Node:
    holder: int                       # line index of the PE holding this node's result
    lo: int                           # interval [lo, hi] of leaves covered
    hi: int
    children: Tuple["Node", ...] = ()  # () for a leaf (then holder == lo == hi)

    @property
    def is_leaf(self): return not self.children

    def height(self) -> int:
        return 0 if self.is_leaf else 1 + max(c.height() for c in self.children)

    def size(self) -> int: return self.hi - self.lo + 1

    def bracketing(self) -> str:
        """algorithm-layer view: the bracketing with the accumulator child marked by '*'."""
        if self.is_leaf: return str(self.holder)
        parts = [("*" if c.holder == self.holder else "") + c.bracketing() for c in self.children]
        return "(" + "+".join(parts) + ")"

    def check(self):
        if self.is_leaf:
            assert self.lo == self.hi == self.holder, self
            return
        assert any(c.holder == self.holder for c in self.children), f"holder {self.holder} not a child's holder"
        pos = self.lo
        for c in self.children:
            c.check(); assert c.lo == pos, f"non-contiguous children at {pos}: {c}"; pos = c.hi + 1
        assert pos == self.hi + 1, self

    def internal_nodes(self) -> List["Node"]:
        out = []
        def rec(n):
            if n.is_leaf: return
            for c in n.children: rec(c)
            out.append(n)
        rec(self); return out

    def stats(self) -> Dict:
        """mapping-level numbers independent of the cost model: depth (dependent hops), max fan-in of a
        holder (its sequential receives), max link distance, total hop-words per partial word."""
        depth = self.height()
        fanin = max((sum(1 for c in n.children if c.holder != n.holder) for n in self.internal_nodes()), default=0)
        maxdist = max((abs(c.holder - n.holder) for n in self.internal_nodes() for c in n.children if c.holder != n.holder), default=0)
        energy = sum(abs(c.holder - n.holder) for n in self.internal_nodes() for c in n.children)
        return {"depth": depth, "max_fanin": fanin, "max_dist": maxdist, "hop_sum": energy, "P": self.size()}


def leaf(i: int) -> Node: return Node(i, i, i)


@dataclass(frozen=True)
class SplitTree:
    """R13 (2026-12-01): the reduced vector is cut into k equal segments and every segment is reduced by its own tree
    over the same line of holders; the k reductions run at the same time.  k = 2 with mirrored trees is WaferLLM's
    MeshGEMV double tree (the two halves travel in opposite directions on the line).  k = 1 is a plain Node."""
    trees: Tuple[Node, ...]

    @property
    def k(self): return len(self.trees)
    @property
    def lo(self): return self.trees[0].lo
    @property
    def hi(self): return self.trees[0].hi
    @property
    def holder(self): return tuple(t.holder for t in self.trees)
    def check(self):
        for t in self.trees: t.check(); assert (t.lo, t.hi) == (self.lo, self.hi)
    def height(self) -> int: return max(t.height() for t in self.trees)
    def size(self) -> int: return self.trees[0].size()
    def bracketing(self) -> str: return " | ".join(t.bracketing() for t in self.trees)
    def internal_nodes(self) -> List[Node]: return [n for t in self.trees for n in t.internal_nodes()]
    def stats(self) -> Dict:
        s = [t.stats() for t in self.trees]
        return {"k": self.k, "depth": max(x["depth"] for x in s), "max_fanin": max(x["max_fanin"] for x in s),
                "max_dist": max(x["max_dist"] for x in s), "hop_sum": sum(x["hop_sum"] for x in s), "P": self.size()}


def split(trees) -> SplitTree: return SplitTree(tuple(trees))

def double(t: Node) -> SplitTree:
    """the double tree: one segment by t, the other by t's mirror image on the same line"""
    return SplitTree((t, _mirror(t, t.lo, t.hi)))


def node(children: List[Node], holder_child: int) -> Node:
    """internal node whose accumulator is children[holder_child]"""
    return Node(children[holder_child].holder, children[0].lo, children[-1].hi, tuple(children))


# ----------------------------------------------------------------------------------------------- families
def chain(lo: int, hi: int, root: int) -> Node:
    """bidirectional chain toward root: (((lo)+lo+1)+...)+root+(...+(hi-1+(hi)))  with the receiver adding at
    every hop (the accumulator is always the child nearer the root)."""
    assert lo <= root <= hi
    above: Optional[Node] = None
    for i in range(lo, root):                       # lo .. root-1 pushing down
        above = leaf(i) if above is None else node([above, leaf(i)], 1)
    below: Optional[Node] = None
    for i in range(hi, root, -1):                   # hi .. root+1 pushing up
        below = leaf(i) if below is None else node([leaf(i), below], 0)
    ch = [c for c in (above, leaf(root), below) if c is not None]
    return node(ch, ch.index(next(c for c in ch if c.holder == root))) if len(ch) > 1 else leaf(root)


def twolevel(P: int, g: int, root: Optional[int] = None) -> Node:
    """WaferLLM two-tree: g groups of P/g, chain inside each group to the group centre, then the group centres
    chained to the column root (the centre of the middle group)."""
    assert P % g == 0
    gs = P // g
    groups = [chain(gi * gs, (gi + 1) * gs - 1, gi * gs + gs // 2) for gi in range(g)]
    if g == 1: return groups[0]
    root = groups[g // 2].holder if root is None else root
    # chain the group trees toward the root group: group trees above push down, below push up
    ri = next(i for i, t in enumerate(groups) if t.holder == root)
    above = None
    for t in groups[:ri]:
        above = t if above is None else node([above, t], 1)
    below = None
    for t in reversed(groups[ri + 1:]):
        below = t if below is None else node([t, below], 0)
    ch = [c for c in (above, groups[ri], below) if c is not None]
    return node(ch, ch.index(groups[ri]))


def binary(lo: int, hi: int, place: str = "left") -> Node:
    if lo == hi: return leaf(lo)
    mid = (lo + hi) // 2
    L, R = binary(lo, mid, place), binary(mid + 1, hi, place)
    if place == "left": return node([L, R], 0)
    if place == "right": return node([L, R], 1)
    # 'mid': accumulate at whichever holder is nearer the interval centre
    c = (lo + hi) / 2
    return node([L, R], 0 if abs(L.holder - c) <= abs(R.holder - c) else 1)


def kary(lo: int, hi: int, K: int, place: str = "mid") -> Node:
    n = hi - lo + 1
    if n == 1: return leaf(lo)
    if n < K: return kary(lo, hi, n, place)
    cuts = [lo + (n * i) // K for i in range(K + 1)]
    ch = [kary(cuts[i], cuts[i + 1] - 1, K, place) for i in range(K)]
    if place == "left": return node(ch, 0)
    if place == "right": return node(ch, K - 1)
    c = (lo + hi) / 2
    return node(ch, min(range(K), key=lambda i: abs(ch[i].holder - c)))


def _binomial_end(lo: int, hi: int, side: str) -> Node:
    """binomial (balanced binary) tree whose root is the `side` end of [lo, hi]"""
    if lo == hi: return leaf(lo)
    mid = (lo + hi) // 2
    L, R = _binomial_end(lo, mid, side), _binomial_end(mid + 1, hi, side)
    return node([L, R], 1 if side == "right" else 0)


def bine_line(lo: int, hi: int, root_side: str = "left") -> Node:
    """Bine tree on a line: halves [lo, mid] and [mid+1, hi] are binomial trees rooted at mid and mid+1 (adjacent
    roots, the mirror step of De Sensi et al.), joined with the accumulator on `root_side`."""
    if lo == hi: return leaf(lo)
    mid = (lo + hi) // 2
    L, R = _binomial_end(lo, mid, "right"), _binomial_end(mid + 1, hi, "left")
    return node([L, R], 0 if root_side == "left" else 1)


def unbalanced(lo: int, hi: int, frac: float = 0.25, place: str = "mid") -> Node:
    """binary tree with the split point at frac of the interval (frac = 0.5 is binary()); place as in binary()"""
    n = hi - lo + 1
    if n == 1: return leaf(lo)
    cut = lo + max(0, min(n - 2, int(round(frac * n)) - 1))      # left child = [lo, cut], right = [cut+1, hi]
    L, R = unbalanced(lo, cut, frac, place), unbalanced(cut + 1, hi, frac, place)
    if place == "left": return node([L, R], 0)
    if place == "right": return node([L, R], 1)
    c = (lo + hi) / 2
    return node([L, R], 0 if abs(L.holder - c) <= abs(R.holder - c) else 1)


def _family(name: str, lo: int, hi: int, place: str = "mid") -> Node:
    if name == "chain": return chain(lo, hi, (lo + hi) // 2)
    if name == "binary": return binary(lo, hi, place)
    if name == "bine": return bine_line(lo, hi)
    if name.startswith("kary"): return kary(lo, hi, int(name[4:]), place)
    raise ValueError(name)


def twophase(P: int, g: int, inner: str = "binary", outer: str = "binary", place: str = "mid") -> Node:
    """two-phase reduction: P/g-PE groups reduced with `inner`, then the g group results with `outer` (the group
    trees become the leaves of the outer shape: the outer family is built over the group holders)."""
    assert P % g == 0 and g >= 2
    gs = P // g
    groups = [_family(inner, gi * gs, (gi + 1) * gs - 1, place) for gi in range(g)]
    # outer shape over the group indices, then every leaf gi is replaced by the group tree
    shape = _family(outer, 0, g - 1, place)
    def graft(n: Node) -> Node:
        if n.is_leaf: return groups[n.holder]
        ch = [graft(c) for c in n.children]
        holder = groups[n.holder].holder
        return node(ch, [c.holder for c in ch].index(holder))
    t = graft(shape); t.check(); return t


@lru_cache(maxsize=None)
def _E_arg(P: int, D: int, C: int):
    """collectives._E_auto with argmin: returns (energy, i) -- root holds the sum of the first i PEs (built with
    contention C-1), the remaining P-i PEs form a subtree of depth D-1 whose root (adjacent, at index i) sends
    last over i hops."""
    if P == 1: return (0.0, None)
    if D <= 0 or C <= 0: return (math.inf, None)
    best = (math.inf, None)
    for i in range(1, P):
        e = _E_arg(i, D, C - 1)[0] + _E_arg(P - i, D - 1, C)[0] + i
        if e < best[0]: best = (e, i)
    return best


def hpdc_preorder(P: int, B: float, lo: int = 0, mirror: bool = False) -> Node:
    """optimal pre-order tree of HPDC'24 Sec 5.5 for P PEs and B words, root at the end `lo` (or `lo+P-1` when
    mirrored).  Pre-order: the root receives from its children in order; each child is itself a pre-order tree."""
    best = (math.inf, None, None)
    for D in range(1, min(P, 64) + 1):
        for C in range(1, P):
            E = _E_arg(P, D, C)[0]
            if E == math.inf: continue
            t = max(C * B, B * E / (P - 1) + P - 1) + D * DF.C.STAGE
            if t < best[0]: best = (t, D, C)
    _, D, C = best
    def build(P, D, C, lo):
        if P == 1: return leaf(lo)
        i = _E_arg(P, D, C)[1]
        left = build(i, D, C - 1, lo)                 # root's own earlier sub-reduction (root = lo)
        right = build(P - i, D - 1, C, lo + i)        # subtree rooted at lo+i, sends last
        return node([left, right], 0)
    t = build(P, D, C, lo)
    return _mirror(t, lo, lo + P - 1) if mirror else t


def _mirror(t: Node, lo: int, hi: int) -> Node:
    m = lambda i: lo + hi - i
    if t.is_leaf: return leaf(m(t.holder))
    ch = [_mirror(c, lo, hi) for c in reversed(t.children)]
    return node(ch, [c.holder for c in ch].index(m(t.holder)))


def all_interval_trees(lo: int, hi: int) -> Iterator[Node]:
    """every (shape, placement) over [lo, hi]: n-ary interval trees, accumulator = any child."""
    if lo == hi:
        yield leaf(lo); return
    n = hi - lo + 1
    # compositions of n into k >= 2 parts
    for k in range(2, n + 1):
        for cuts in itertools.combinations(range(lo + 1, hi + 1), k - 1):
            bounds = [lo] + list(cuts) + [hi + 1]
            parts = [(bounds[i], bounds[i + 1] - 1) for i in range(k)]
            for ch in itertools.product(*[list(all_interval_trees(a, b)) for a, b in parts]):
                for hc in range(k):
                    yield node(list(ch), hc)


def count_interval_trees(n: int) -> int:
    @lru_cache(maxsize=None)
    def f(n):
        if n == 1: return 1
        tot = 0
        for k in range(2, n + 1):
            for cuts in itertools.combinations(range(1, n), k - 1):
                b = [0] + list(cuts) + [n]; prod = 1
                for i in range(k): prod *= f(b[i + 1] - b[i])
                tot += prod * k
        return tot
    return f(n)


def mutate(t: Node, rng: random.Random) -> Node:
    """one random local change: re-pick the accumulator of a node, re-split a node's interval, or merge a
    node with its parent (flatten) / split a node's children into two groups."""
    nodes = t.internal_nodes()
    tgt = rng.choice(nodes)
    kind = rng.choice(["holder", "resplit", "flatten", "group"])
    def rebuild(n: Node) -> Node:
        if n is tgt:
            ch = list(n.children)
            if kind == "holder":
                return node(ch, rng.randrange(len(ch)))
            if kind == "resplit":
                k = rng.randint(2, min(n.size(), 6))
                cuts = sorted(rng.sample(range(n.lo + 1, n.hi + 1), k - 1)) if n.size() > k - 1 else []
                b = [n.lo] + cuts + [n.hi + 1]
                parts = [random_tree(b[i], b[i + 1] - 1, rng) for i in range(len(b) - 1)]
                return node(parts, rng.randrange(len(parts)))
            if kind == "flatten" and any(not c.is_leaf for c in ch):
                i = rng.choice([i for i, c in enumerate(ch) if not c.is_leaf])
                new = ch[:i] + list(ch[i].children) + ch[i + 1:]
                hc = [c.holder for c in new].index(n.holder) if n.holder in [c.holder for c in new] else rng.randrange(len(new))
                return node(new, hc)
            if kind == "group" and len(ch) >= 3:
                a = rng.randrange(0, len(ch) - 1); b = rng.randrange(a + 2, len(ch) + 1)
                sub = node(ch[a:b], rng.randrange(b - a))
                new = ch[:a] + [sub] + ch[b:]
                hs = [c.holder for c in new]
                return node(new, hs.index(n.holder) if n.holder in hs else rng.randrange(len(new)))
            return n
        if n.is_leaf: return n
        ch = [rebuild(c) for c in n.children]
        hs = [c.holder for c in ch]
        return node(ch, hs.index(n.holder) if n.holder in hs else rng.randrange(len(ch)))
    out = rebuild(t); out.check(); return out


def random_tree(lo: int, hi: int, rng: random.Random, maxk: int = 6) -> Node:
    if lo == hi: return leaf(lo)
    n = hi - lo + 1
    k = rng.randint(2, min(n, maxk))
    cuts = sorted(rng.sample(range(lo + 1, hi + 1), k - 1))
    b = [lo] + cuts + [hi + 1]
    ch = [random_tree(b[i], b[i + 1] - 1, rng, maxk) for i in range(k)]
    return node(ch, rng.randrange(k))


# ----------------------------------------------------------------------------------------------- lowering
def gemv_tree(h: int, w: int, M: int, N: int, tree, name: str = "") -> DF.DFSchedule:
    """GEMV y = x W in WaferLLM's layout (see dataflow.gemv) with the column reduction given by `tree`
    (a Node over the line 0..h-1 applied to every column, or a SplitTree: k segments of every column block,
    each reduced by its own tree at the same time).  Block names carry the segment index when k > 1
    (W0/W1 of Mt x Nt/k words, y0/y1 of Nt/k words); S.gemv gives the matvec dims per segment."""
    st = tree if isinstance(tree, SplitTree) else SplitTree((tree,))
    st.check(); assert st.lo == 0 and st.hi == h - 1
    k = st.k; Mt, Nt = M // h, N // w; assert Nt % k == 0, "segments must divide the column block"
    Ns = Nt // k
    seg = (lambda s: str(s)) if k > 1 else (lambda s: "")
    def home(blk): return (blk[1], blk[2])
    initial = {("W" + seg(s), py, px) for s in range(k) for py in range(h) for px in range(w)} | {("x", py, px) for py in range(h) for px in range(w)}
    steps = []; required = set()
    s0 = DF.Step()
    for py in range(h):
        for px in range(w):
            for s in range(k):
                s0.op((py, px), "matvec", 2 * Mt * Ns, [("x", py, px), ("W" + seg(s), py, px)], [("y" + seg(s), py, px)])
                required.add(((py, px), "matvec", ("y" + seg(s), py, px)))
    steps.append(s0)
    by_height: Dict[int, List[Tuple[int, Node]]] = {}
    for s, tr in enumerate(st.trees):
        for n in tr.internal_nodes():
            by_height.setdefault(n.height(), []).append((s, n))
    for hgt in sorted(by_height):
        stp = DF.Step()
        for s, n in by_height[hgt]:
            y = "y" + seg(s)
            for c in n.children:
                if c.holder == n.holder: continue
                for px in range(w):
                    stp.comms.append(((y, c.holder, px), (c.holder, px), "col", [(n.holder, px)]))
                    stp.op((n.holder, px), "add", Ns, [(y, n.holder, px), (y, c.holder, px)], [(y, n.holder, px)])
        steps.append(stp)
    S = DF.DFSchedule(h, w, 1, home, initial, steps, required, name=name or f"gemv tree {st.bracketing()} M={M} N={N}")
    S.block_words = lambda blk: Mt * Ns if blk[0].startswith("W") else (Mt if blk[0] == "x" else Ns)
    S.gemv = (Mt, Ns, st.holder[0] if k == 1 else st.holder)
    S.tree = tree
    return S


def reduce_tree_schedule(P: int, B: int, tree: Node, axis: str = "col") -> DF.DFSchedule:
    """a bare reduction (no matvec) of B-word partials along one line of P PEs -- for calibration and for the
    cross-layer reduces of the 3D / 2.5D families."""
    tree.check()
    def home(blk): return (blk[1], 0) if axis == "col" else (0, blk[1])
    initial = {("p", i) for i in range(P)}
    steps = []
    by_height: Dict[int, List[Node]] = {}
    for n in tree.internal_nodes(): by_height.setdefault(n.height(), []).append(n)
    for hgt in sorted(by_height):
        st = DF.Step()
        for n in by_height[hgt]:
            for c in n.children:
                if c.holder == n.holder: continue
                st.comms.append((("p", c.holder), home(("p", c.holder)), axis, [home(("p", n.holder))]))
                st.op(home(("p", n.holder)), "add", B, [("p", n.holder), ("p", c.holder)], [("p", n.holder)])
        steps.append(st)
    S = DF.DFSchedule(P if axis == "col" else 1, 1 if axis == "col" else P, 1, home, initial, steps, set(), name=f"reduce {tree.bracketing()}")
    S.block_words = lambda blk: B
    S.tree = tree
    return S
