"""
Dataflow schedules: the v0.4 primitives generalised from "shift a tile" to "a named block
moves (multicast along a line) and typed local ops consume/produce blocks", so that the
triangular kernels are built, VERIFIED and COSTED by the same machinery as GEMM instead of
by hand formulas.

Objects
  block id      ("L", i, j), ("B", i, c), ("X", i, c) ...   (b x b tiles; versions are implicit:
                an op that updates B_{i,c} in place keeps the id, dependencies are by step order)
  home(block)   the PE that owns it initially: block-cyclic (i mod h, j mod w)
  Step          comms : list of (block, src PE, axis, dest PEs)  multicast along src's row/column
                ops   : dict PE -> list of (name, flops, inputs, outputs)
Verifier        every comm source holds the block; every op input is held (home, received
                earlier, or produced earlier at that PE); every required op happens exactly once.
Cost per step   comm = max(C, E/N + L) + STAGE with the single-port contention C = words sent
                (once per stream) + received at the busiest PE, E/N = busiest directional link
                (a line multicast loads each link once), L = longest path;  compute = busiest
                PE's flops * gamma (ops on a PE serialise).  I/O per PE = busiest PE's words.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Callable
import collectives as C

PE = Tuple[int, int]
Block = tuple


# ---------------------------------------------------------------------------- block VIEWS (2026-11-26)
# A message may carry a rectangular VIEW of a 2-D block instead of the whole block, and land straight into a view of
# the receiver's own block of the same name (halo exchange without strip copies).  A view is an ordinary block name
# so every layer that passes block names through is unchanged:  "<base>@r0.nr.c0.nc>r1.c1"  = rows r0.., cols c0..
# of the sender's <base> block (nr x nc words), landing at rows r1.., cols c1.. of the receiver's <base> block.
def view_name(base: str, r0: int, nr: int, c0: int, nc: int, r1: int, c1: int, nf: int = 1, fs: int = 0) -> str:
    """a rectangle of block `base`: rows r0.., nr of them, cols c0.., nc of them, landing at (r1, c1) of the receiver's
    block.  nf > 1 (field bundle, 2026-12-02): the same rectangle of nf frames fs words apart, the first being `base`
    (its bundle mates follow it in the store), moved by ONE 3-D DSD."""
    return f"{base}@{r0}.{nr}.{c0}.{nc}>{r1}.{c1}" + (f"|{nf}.{fs}" if nf > 1 else "")


def parse_view(name: str):
    """-> (base, r0, nr, c0, nc, r1, c1) or None   (the frame count of a bundle view: view_frames)"""
    if "@" not in name: return None
    base, rest = name.split("@"); rest = rest.split("|")[0]; src, dst = rest.split(">")
    r0, nr, c0, nc = (int(x) for x in src.split(".")); r1, c1 = (int(x) for x in dst.split("."))
    return base, r0, nr, c0, nc, r1, c1


def view_frames(name: str):
    """-> (nf, frame stride) of a view name; (1, 0) for a plain 2-D view"""
    if "|" not in name: return 1, 0
    nf, fs = name.split("|")[1].split("."); return int(nf), int(fs)


LITE = False     # when True, generators keep only per-PE flops and (src, axis) multicasts (cost mode)


@dataclass
class Step:
    comms: List[Tuple[Block, PE, str, List[PE]]] = field(default_factory=list)
    ops: Dict[PE, List[Tuple[str, float, List[Block], List[Block]]]] = field(default_factory=dict)
    flops: Dict[PE, float] = field(default_factory=dict)          # lite
    casts: List[Tuple[PE, str]] = field(default_factory=list)      # lite: (src, axis) line multicasts
    produced: Dict[PE, int] = field(default_factory=dict)          # lite: persistent blocks produced

    def op(self, pe: PE, name: str, flops: float, ins: List[Block], outs: List[Block]):
        if LITE:
            self.flops[pe] = self.flops.get(pe, 0.0) + flops
            if name in ("trsm", "trsmrt", "chol"):                  # outputs that persist (X, L)
                self.produced[pe] = self.produced.get(pe, 0) + len(outs)
        else:
            self.ops.setdefault(pe, []).append((name, flops, ins, outs))

    def cast(self, blk: Block, src: PE, axis: str, dests: List[PE]):
        if LITE:
            self.casts.append((src, axis))
        else:
            self.comms.append((blk, src, axis, dests))


@dataclass
class DFSchedule:
    h: int
    w: int
    b: int                                    # tile size (words per tile = b*b)
    home: Callable[[Block], PE]
    initial: Set[Block]
    steps: List[Step]
    required: Set[Tuple[PE, str, Block]]      # (pe, opname, output block) that must happen once
    name: str = ""

    def words_of(self, blk) -> int:
        """words carried by a block; b*b unless the schedule installs a block_words function (GEMV: tiles,
        vectors and partial sums have different sizes)"""
        v = parse_view(blk[0]) if isinstance(blk[0], str) else None
        if v: return v[2] * v[4] * view_frames(blk[0])[0]
        f = getattr(self, "block_words", None)
        return f(blk) if f else self.b * self.b

    # ------------------------------------------------------------------ verification
    def verify(self) -> Tuple[bool, str]:
        held: Dict[PE, Set[Block]] = {}
        for blk in self.initial:
            held.setdefault(self.home(blk), set()).add(blk)
        done: Dict[Tuple[PE, str, Block], int] = {}
        for s, st in enumerate(self.steps):
            for blk, src, axis, dests in st.comms:
                if blk not in held.get(src, set()):
                    return False, f"step {s}: {src} multicasts {blk} it does not hold"
                for d in dests:
                    held.setdefault(d, set()).add(blk)
            for pe, ops in st.ops.items():
                for name, flops, ins, outs in ops:
                    for blk in ins:
                        if blk not in held.get(pe, set()):
                            return False, f"step {s}: {pe} op {name} needs {blk} which it does not hold"
                    for blk in outs:
                        held.setdefault(pe, set()).add(blk)
                        key = (pe, name, blk)
                        done[key] = done.get(key, 0) + 1
        for key in self.required:
            if done.get(key, 0) != 1:
                return False, f"required {key} done {done.get(key, 0)} times"
        return True, "ok"

    # ------------------------------------------------------------------ memory
    def mem_words(self) -> float:
        """peak blocks held per PE (home + received + produced) x b^2"""
        held: Dict[PE, Set[Block]] = {}
        for blk in self.initial:
            held.setdefault(self.home(blk), set()).add(blk)
        peak = max((len(v) for v in held.values()), default=0)
        for st in self.steps:
            for blk, src, axis, dests in st.comms:
                for d in dests:
                    held.setdefault(d, set()).add(blk)
            for pe, ops in st.ops.items():
                for _, _, _, outs in ops:
                    for blk in outs:
                        held.setdefault(pe, set()).add(blk)
            peak = max(peak, max((len(v) for v in held.values()), default=0))
        return peak * self.b * self.b

    # ------------------------------------------------------------------ cost (both representations)
    def cost(self, hw) -> Dict:
        words = self.b * self.b
        h, w = self.h, self.w
        total = comm_total = compute_total = 0.0
        io: Dict[PE, float] = {}
        persistent: Dict[PE, int] = {}
        for blk in self.initial:
            persistent[self.home(blk)] = persistent.get(self.home(blk), 0) + 1
        peak = max(persistent.values(), default=0)
        for st in self.steps:
            sent: Dict[PE, float] = {}; recv: Dict[PE, float] = {}
            load: Dict[Tuple, float] = {}; maxhop = 0
            casts = st.casts if LITE else [(src, axis) for (_, src, axis, _) in st.comms]
            for src, axis in casts:
                sent[src] = sent.get(src, 0.0) + words
                if axis == "row":
                    for j in range(w):
                        if j != src[1]:
                            recv[(src[0], j)] = recv.get((src[0], j), 0.0) + words
                    for link in range(src[1], w - 1): load[("row", src[0], link, "E")] = words
                    for link in range(0, src[1]): load[("row", src[0], link, "W")] = words
                    maxhop = max(maxhop, src[1], w - 1 - src[1])
                else:
                    for i in range(h):
                        if i != src[0]:
                            recv[(i, src[1])] = recv.get((i, src[1]), 0.0) + words
                    for link in range(src[0], h - 1): load[("col", src[1], link, "S")] = words
                    for link in range(0, src[0]): load[("col", src[1], link, "N")] = words
                    maxhop = max(maxhop, src[0], h - 1 - src[0])
            busiest = max([sent.get(p, 0) + recv.get(p, 0) for p in set(sent) | set(recv)] or [0.0])
            EN = max(load.values()) if load else 0.0
            comm = (max(busiest * hw.link, EN * hw.link + maxhop * hw.alpha) + C.STAGE) if casts else 0.0
            if LITE:
                compute = max(st.flops.values(), default=0.0) * hw.gamma
                for pe, k in st.produced.items():
                    persistent[pe] = persistent.get(pe, 0) + k
            else:
                compute = max([sum(f for _, f, _, _ in ops) for ops in st.ops.values()] or [0.0]) * hw.gamma
                for pe, ops in st.ops.items():
                    persistent[pe] = persistent.get(pe, 0) + sum(len(outs) for name, _, _, outs in ops if name in ("trsm", "trsmrt", "chol"))
            for p in set(sent) | set(recv):
                io[p] = io.get(p, 0.0) + sent.get(p, 0.0) + recv.get(p, 0.0)
                peak = max(peak, persistent.get(p, 0) + recv.get(p, 0.0) / words)
            total += comm + compute; comm_total += comm; compute_total += compute
        return {"cost": total, "comm": comm_total, "compute": compute_total, "steps": len(self.steps),
                "io_max": max(io.values()) if io else 0.0,
                "io_mean": (sum(io.values()) / (h * w)) if io else 0.0,
                "mem": peak * words, "mem_ok": peak * words <= hw.mem}


# ---------------------------------------------------------------------------- helpers
def cyclic_home(h, w):
    return lambda blk: (blk[1] % h, blk[2] % w)


def mirror_home(h, w, which="band"):
    """symmetric-fold placements for triangular problems (Cholesky / LU): the lower triangle alone covers only the
    PEs below the diagonal of each h x w tile of blocks (36/64 for an 8x8 grid at nb=8), so SOME blocks are placed
    at the transposed coordinate (j % h, i % w) to fill the upper-triangle PEs.  which = which blocks are mirrored:
      band  blocks whose h x w tile has (i//h + j//w) odd   -> whole tiles alternate, keeps rows/cols of a tile on a
            line (measured best: chol 8x8 calib2 n=128 99,948 vs cyclic 108,722; n=256 397,242 vs 435,974)
      par   blocks with (i + j) odd (checkerboard)
      col   blocks in odd block columns
    Any mirrored block still has a unique home; the scheduler is owner-computes so nothing else changes."""
    def home(blk):
        i, j = blk[-2], blk[-1]
        odd = {"band": ((i // h) + (j // w)) % 2, "par": (i + j) % 2, "col": j % 2}[which]
        return (j % h, i % w) if odd else (i % h, j % w)
    return home


PLACEMENTS = ("cyclic", "blocked", "mirror_band", "mirror_par", "mirror_col", "bc2")


def placement(kind, h, w, nb):
    """the --place families by name (used by wc.py, layering.search, blockprog.Placement)"""
    if kind == "cyclic": return cyclic_home(h, w)
    if kind == "blocked": return blocked_home(h, w, nb)
    if kind.startswith("mirror_"): return mirror_home(h, w, kind[7:])
    if kind.startswith("bc"):                       # block-cyclic with r x r super-blocks
        r = int(kind[2:]); return lambda blk: ((blk[-2] // r) % h, (blk[-1] // r) % w)
    raise ValueError(f"unknown placement {kind}; known: {PLACEMENTS}")


def row_pes(pe: PE, w: int, exclude_self=True) -> List[PE]:
    return [(pe[0], j) for j in range(w) if not (exclude_self and j == pe[1])]


def col_pes(pe: PE, h: int, exclude_self=True) -> List[PE]:
    return [(i, pe[1]) for i in range(h) if not (exclude_self and i == pe[0])]


# ---------------------------------------------------------------------------- TRSM: L X = B, 2D block-cyclic
def trsm_2d(h, w, n, r, b, lookahead=False) -> DFSchedule:
    """stage i: (1) L_ii multicast along its row to the PEs holding B_{i,*}; (2) they solve
    X_{i,c} = L_ii^{-1} B_{i,c}; (3) every X_{i,c} multicast down its column; every L_{ji}
    (j>i) multicast along its row; (4) B_{j,c} -= L_{ji} X_{i,c} for all j>i, c.
    Three sub-steps per stage (dependencies: solve needs L_ii; update needs X_{i,c} and L_{ji}).
    With lookahead, the L_{ji} broadcasts of stage i are issued one stage early (they do not
    depend on X), overlapping with stage i-1's solve."""
    nb, rb = n // b, r // b
    home = cyclic_home(h, w)
    initial = {("L", i, j) for i in range(nb) for j in range(i + 1)} | {("B", i, c) for i in range(nb) for c in range(rb)}
    steps: List[Step] = []
    required = set()
    pre_sent: Set[Tuple[Block, PE]] = set()
    for i in range(nb):
        s1, s2, s3 = Step(), Step(), Step()
        Lii = ("L", i, i); src = home(Lii)
        dests = [p for p in row_pes(src, w)]
        s1.cast(Lii, src, "row", dests)
        if lookahead and i + 1 < nb:
            for j in range(i + 2, nb):
                Lji = ("L", j, i + 1); sj = home(Lji)
                if (Lji, sj) not in pre_sent:
                    s1.cast(Lji, sj, "row", row_pes(sj, w)); pre_sent.add((Lji, sj))
        for c in range(rb):
            Bic = ("B", i, c); pe = home(Bic)
            s2.op(pe, "trsm", b * b * b, [Lii, Bic], [("X", i, c)])
            required.add((pe, "trsm", ("X", i, c)))
        for c in range(rb):
            Xic = ("X", i, c); pe = home(("B", i, c))
            s3.cast(Xic, pe, "col", col_pes(pe, h))
        for j in range(i + 1, nb):
            Lji = ("L", j, i); sj = home(Lji)
            if (Lji, sj) not in pre_sent:
                s3.cast(Lji, sj, "row", row_pes(sj, w)); pre_sent.add((Lji, sj))
        s4 = Step()
        for j in range(i + 1, nb):
            for c in range(rb):
                Bjc = ("B", j, c); pe = home(Bjc)
                s4.op(pe, "gemm", 2 * b * b * b, [("L", j, i), ("X", i, c), Bjc], [Bjc])
        steps += [s1, s2, s3, s4]
    return DFSchedule(h, w, b, home, initial, steps, required, name=f"trsm_2d n={n} r={r} b={b} lookahead={lookahead}")


# ---------------------------------------------------------------------------- Cholesky, right-looking 2D block-cyclic
def blocked_home(h, w, nb):
    """official-benchmark style static layout: block (i, j) on PE (i // (nb/h), j // (nb/w)) -- each PE owns a
    contiguous (nb/h) x (nb/w) patch of blocks; retired columns idle"""
    rh, rw = max(1, nb // h), max(1, nb // w)
    return lambda blk: (blk[1] // rh, blk[2] // rw)


def chol_2d(h, w, n, b, layout="cyclic") -> DFSchedule:
    """stage i: (1) chol of A_ii locally on its home PE; (2) L_ii multicast down its column;
    (3) L_{ji} = A_{ji} L_ii^{-T} on the PEs of column i; (4) L_{ji} multicast along row j and
    down column j (as L_{ji}^T for the symmetric update); (5) A_{jk} -= L_{ji} L_{ki}^T, k<=j."""
    nb = n // b
    home = cyclic_home(h, w) if layout == "cyclic" else blocked_home(h, w, nb)
    initial = {("A", i, j) for i in range(nb) for j in range(i + 1)}
    steps: List[Step] = []
    required = set()
    for i in range(nb):
        s1, s2, s3, s4, s5 = Step(), Step(), Step(), Step(), Step()
        Aii = ("A", i, i); pii = home(Aii)
        s1.op(pii, "chol", b ** 3 / 3, [Aii], [("L", i, i)])
        required.add((pii, "chol", ("L", i, i)))
        s2.cast(("L", i, i), pii, "col", col_pes(pii, h))
        for j in range(i + 1, nb):
            Aji = ("A", j, i); pj = home(Aji)
            s3.op(pj, "trsmrt", b ** 3, [("L", i, i), Aji], [("L", j, i)])      # L_ji = A_ji L_ii^{-T}
            required.add((pj, "trsmrt", ("L", j, i)))
        s4b = Step()
        for j in range(i + 1, nb):
            Lji = ("L", j, i); pj = home(Lji)
            s4.cast(Lji, pj, "row", row_pes(pj, w))        # A_{j,k} (k<=j) on row j needs L_{ji}
        for k in range(i + 1, nb):
            # A_{j,k} (j>k) on column k needs L_{ki}^T: after the row multicast the diagonal-column
            # PE (k mod h, k mod w) holds L_{ki}; it multicasts it down column k
            Lki = ("L", k, i); pk = home(("A", k, k))           # the PE of the diagonal block (k,k) holds L_ki after the row cast
            s4b.cast(Lki, pk, "col", col_pes(pk, h))
        for j in range(i + 1, nb):
            for k in range(i + 1, j + 1):
                Ajk = ("A", j, k); pe = home(Ajk)
                s5.op(pe, "syrk" if j == k else "gemm", (b ** 3 if j == k else 2 * b ** 3),
                      [("L", j, i), ("L", k, i), Ajk], [Ajk])
        steps += [s1, s2, s3, s4, s4b, s5]
    return DFSchedule(h, w, b, home, initial, steps, required, name=f"chol_2d n={n} b={b} layout={layout}")


# ---------------------------------------------------------------------------- asynchronous (dataflow) cost
def cost_async(self: DFSchedule, hw) -> Dict:
    """per-PE timelines instead of global stage barriers: a PE starts its ops of a step as soon
    as it has finished its previous ops AND every multicast reaching it in this step has
    arrived (sender's finish + transfer); the CSL execution model (tasks fire on wavelet
    arrival) gives this overlap for free.  Lookahead is therefore implicit.  Lite mode."""
    words = self.b * self.b
    h, w = self.h, self.w
    finish: Dict[PE, float] = {}
    for st in self.steps:
        casts = st.casts if LITE else [(src, axis) for (_, src, axis, _) in st.comms]
        arrival: Dict[PE, float] = {}
        # single-port serialisation at a sender: its casts leave one after another
        per_src: Dict[PE, int] = {}
        for src, axis in casts:
            per_src[src] = per_src.get(src, 0) + 1
        seen_src: Dict[PE, int] = {}
        for src, axis in casts:
            k = seen_src.get(src, 0); seen_src[src] = k + 1
            t_send = finish.get(src, 0.0) + k * words * hw.link
            if axis == "row":
                for j in range(w):
                    if j != src[1]:
                        t = t_send + words * hw.link + abs(j - src[1]) * hw.alpha + C.STAGE
                        arrival[(src[0], j)] = max(arrival.get((src[0], j), 0.0), t)
            else:
                for i in range(h):
                    if i != src[0]:
                        t = t_send + words * hw.link + abs(i - src[0]) * hw.alpha + C.STAGE
                        arrival[(i, src[1])] = max(arrival.get((i, src[1]), 0.0), t)
        # receivers: single-port serialisation of incoming words
        recv_count: Dict[PE, int] = {}
        for src, axis in casts:
            if axis == "row":
                for j in range(w):
                    if j != src[1]: recv_count[(src[0], j)] = recv_count.get((src[0], j), 0) + 1
            else:
                for i in range(h):
                    if i != src[0]: recv_count[(i, src[1])] = recv_count.get((i, src[1]), 0) + 1
        flops = st.flops if LITE else {pe: sum(f for _, f, _, _ in ops) for pe, ops in st.ops.items()}
        pes = set(arrival) | set(flops)
        for pe in pes:
            ready = max(finish.get(pe, 0.0), arrival.get(pe, 0.0) + max(0, recv_count.get(pe, 0) - 1) * words * hw.link)
            finish[pe] = ready + flops.get(pe, 0.0) * hw.gamma
    makespan = max(finish.values()) if finish else 0.0
    return {"cost": makespan, "steps": len(self.steps)}


DFSchedule.cost_async = cost_async


# ---------------------------------------------------------------------------- 2.5D Cholesky (layered Schur accumulation)
def chol_25d(h, w, n, b, c_r, c_c, lookahead=False) -> "DFSchedule":
    """2.5D Cholesky on c = c_r*c_c interleaved layers, panel width = c block columns.
    Every layer holds a block-cyclic copy of the lower triangle (blocks ("A", layer, i, j)).
    Stage k (owner layer l_k = k mod c, panel columns kc..kc+c-1):
      1. panel factorisation on the owner layer: for t in 0..c-1: chol(kc+t) -> in-layer column
         multicast of L_diag -> trsmrt on the panel column -> within-panel updates (2D style);
      2. panel distribution: block column kc+l of L goes to layer l (two hops: row, then column);
      3. trailing update split across layers: layer l applies L(.,kc+l) L(.,kc+l)^T to its copy
         of the trailing matrix (in-layer row and column multicasts, then local gemmnt/syrk);
      4. Schur accumulation: the next panel's block columns are reduced across layers to
         the next owner (star: c-1 sends + adds).
    The partial sums on non-owner layers stay partial -- that is the 2.5D trick.
    lookahead is implicit in the emitted dataflow programs (a PE only waits for its own
    receives); the flag only changes the step bookkeeping used by the synchronous cost."""
    c = c_r * c_c
    nb = n // b
    assert nb % c == 0, "n/b must be a multiple of the layer count"
    h_l, w_l = h // c_r, w // c_c
    layers = [(lr, lc) for lr in range(c_r) for lc in range(c_c)]
    def lid(lr, lc): return lr * c_c + lc
    def pe_of(layer, i, j):                       # block (i, j) in `layer` (index)
        lr, lc = layers[layer]
        return (lr + c_r * (i % h_l), lc + c_c * (j % w_l))
    def A(l, i, j): return ("A", l, i, j)
    def L(i, j): return ("L", i, j)
    initial = {A(l, i, j) for l in range(c) for i in range(nb) for j in range(i + 1)}
    home = {}
    for blk in initial:
        home[blk] = pe_of(blk[1], blk[2], blk[3])
    steps: List[Step] = []
    required = set()
    words = b * b

    def line_cast(blk, src, dests):
        """multicast of blk from src to dests, all on one physical row or column; returns a Step comm"""
        dests = [d for d in dests if d != src]
        if not dests:
            return None
        if all(d[0] == src[0] for d in dests):
            return (blk, src, "row", dests)
        assert all(d[1] == src[1] for d in dests), (src, dests)
        return (blk, src, "col", dests)

    for k in range(nb // c):
        owner = k % c
        p0 = k * c
        # ---- 1. panel factorisation on the owner layer (2D block-cyclic within the layer)
        for t in range(c):
            col = p0 + t
            s1, s2, s3 = Step(), Step(), Step()
            pd = pe_of(owner, col, col)
            s1.op(pd, "chol", b ** 3 / 3, [A(owner, col, col)], [L(col, col)])
            required.add((pd, "chol", L(col, col)))
            rows_below = list(range(col + 1, nb))
            cm = line_cast(L(col, col), pd, sorted({pe_of(owner, j, col) for j in rows_below}))
            if cm: s2.comms.append(cm)
            for j in rows_below:
                pj = pe_of(owner, j, col)
                s3.op(pj, "trsmrt", b ** 3, [L(col, col), A(owner, j, col)], [L(j, col)])
                required.add((pj, "trsmrt", L(j, col)))
            steps += [s1, s2, s3]
            # within-panel updates: columns col+1 .. p0+c-1 need L(j,col) (row) and L(i,col) (column)
            panel_cols = list(range(col + 1, p0 + c))
            if panel_cols:
                s4, s4b, s5 = Step(), Step(), Step()
                for j in rows_below:
                    pj = pe_of(owner, j, col)
                    dests = sorted({pe_of(owner, j, i) for i in panel_cols if i <= j})
                    cm = line_cast(L(j, col), pj, dests)
                    if cm: s4.comms.append(cm)
                for i in panel_cols:
                    # L(i,col) must reach the PEs of blocks (j,i), j>i: after the row multicast the
                    # diagonal-column PE of block (i,i) holds L(i,col); multicast it down its column
                    pii = pe_of(owner, i, i)
                    dests = sorted({pe_of(owner, j, i) for j in range(i + 1, nb)})
                    cm = line_cast(L(i, col), pii, dests)
                    if cm: s4b.comms.append(cm)
                for i in panel_cols:
                    for j in range(i, nb):
                        pji = pe_of(owner, j, i)
                        s5.op(pji, "syrk" if j == i else "gemm", (b ** 3 if j == i else 2 * b ** 3),
                              [L(j, col), L(i, col), A(owner, j, i)], [A(owner, j, i)])
                steps += [s4, s4b, s5]
        # ---- 2. panel distribution: block column p0+l of L (rows >= next panel) to layer l
        trailing = list(range(p0 + c, nb))
        if trailing:
            d1, d2 = Step(), Step()
            for l in range(c):
                col = p0 + l
                if l == owner:
                    continue
                lr_o, lc_o = layers[owner]; lr_l, lc_l = layers[l]
                for j in trailing:
                    src = pe_of(owner, j, col)
                    mid = (src[0], src[1] - lc_o + lc_l)             # same row, destination layer's column phase
                    dst = pe_of(l, j, col)
                    assert dst == (mid[0] - lr_o + lr_l, mid[1]), (src, mid, dst)
                    if mid != src:
                        d1.comms.append((L(j, col), src, "row", [mid]))
                    if dst != mid:
                        d2.comms.append((L(j, col), mid, "col", [dst]))
            steps += [d1, d2]
            # ---- 3. trailing update on every layer with its own panel column
            u1, u1b, u2 = Step(), Step(), Step()
            for l in range(c):
                col = p0 + l
                for j in trailing:
                    pj = pe_of(l, j, col)
                    dests = sorted({pe_of(l, j, i) for i in trailing if i <= j})
                    cm = line_cast(L(j, col), pj, dests)
                    if cm: u1.comms.append(cm)
                for i in trailing:
                    pii = pe_of(l, i, i)
                    dests = sorted({pe_of(l, j, i) for j in range(i + 1, nb)})
                    cm = line_cast(L(i, col), pii, dests)
                    if cm: u1b.comms.append(cm)
                for i in trailing:
                    for j in range(i, nb):
                        pji = pe_of(l, j, i)
                        u2.op(pji, "syrk" if j == i else "gemm", (b ** 3 if j == i else 2 * b ** 3),
                              [L(j, col), L(i, col), A(l, j, i)], [A(l, j, i)])
            steps += [u1, u1b, u2]
            # ---- 4. Schur accumulation: reduce the NEXT panel's block columns to the next owner
            nxt = (k + 1) % c
            next_cols = list(range(p0 + c, p0 + 2 * c))
            r1, r2, r3 = Step(), Step(), Step()
            for l in range(c):
                if l == nxt:
                    continue
                lr_s, lc_s = layers[l]; lr_d, lc_d = layers[nxt]
                for i in next_cols:
                    for j in range(i, nb):
                        src = pe_of(l, j, i)
                        mid = (src[0], src[1] - lc_s + lc_d)
                        dst = pe_of(nxt, j, i)
                        if mid != src:
                            r1.comms.append((A(l, j, i), src, "row", [mid]))
                        if dst != mid:
                            r2.comms.append((A(l, j, i), mid, "col", [dst]))
                        r3.op(dst, "add", words, [A(nxt, j, i), A(l, j, i)], [A(nxt, j, i)])
            steps += [r1, r2, r3]
    S = DFSchedule(h, w, b, lambda blk: home[blk], initial, steps, required,
                   name=f"chol_25d n={n} b={b} c={c_r}x{c_c} lookahead={lookahead}")
    S.layers = (c_r, c_c)
    # partial-sum copies: only layer 0 starts from A; the other layers' copies start at ZERO and
    # accumulate updates (the Schur accumulation sums them at the owner before each panel)
    S.zero_init = {blk for blk in initial if blk[1] != 0}
    return S


# ---------------------------------------------------------------------------- GEMV: y = x W on an h x w grid
def gemv(h, w, M, N, strategy="wl_twotree", groups=2) -> "DFSchedule":
    """Row-vector GEMV y[N] = x[M] . W[M x N], WaferLLM MeshGEMV's data layout: PE (py, px) holds the W tile
    W[py*Mt:(py+1)*Mt, px*Nt:(px+1)*Nt] (block ("W", py, px)), its x segment x[py*Mt:...] (block ("x", py, px),
    replicated along the row), computes the partial y_py[px] = x_py . W_tile (block ("y", py, px)), and the
    partials of a column px are reduced along the column to a root.  Strategies for the column reduction:
      wl_twotree : WaferLLM's two-phase bidirectional chains -- the column is split into `groups` groups; in
                   each group the PEs above the group root push down, the ones below push up (chain, add at
                   each hop); then the group roots reduce the same way to the column root
      chain      : one bidirectional chain over the whole column (groups = 1)
      tree       : binary tree (log steps): at step s, PEs with (py >> s) odd send to (py >> s) - 1 << s
    Block sizes differ: W tiles Mt*Nt, x segments Mt, y partials Nt -> block_words is installed."""
    Mt, Nt = M // h, N // w
    def home(blk): return (blk[1], blk[2])
    initial = {("W", py, px) for py in range(h) for px in range(w)} | {("x", py, px) for py in range(h) for px in range(w)}
    steps = []; required = set()
    s0 = Step()
    for py in range(h):
        for px in range(w):
            s0.op((py, px), "matvec", 2 * Mt * Nt, [("x", py, px), ("W", py, px)], [("y", py, px)])
            required.add(((py, px), "matvec", ("y", py, px)))
    steps.append(s0)
    def reduce_segment(members, root, px, step_list):
        """bidirectional chain over `members` (sorted) toward root: each hop one step; the receiver adds"""
        above = [m for m in members if m < root]; below = [m for m in members if m > root]
        chains = []
        if above: chains.append(above[::-1])                   # farthest first? no: nearest to root last
        # push down: topmost sends to the next, which adds and forwards
        seq_down = above                                       # ascending py toward root
        seq_up = below[::-1]                                   # descending py toward root
        L = max(len(seq_down), len(seq_up))
        for k in range(L):
            st = Step()
            if k < len(seq_down):
                src = seq_down[k]; dst = seq_down[k + 1] if k + 1 < len(seq_down) else root
                st.comms.append((("y", src, px), (src, px), "col", [(dst, px)]))
                st.op((dst, px), "add", Nt, [("y", dst, px), ("y", src, px)], [("y", dst, px)])
            if k < len(seq_up):
                src = seq_up[k]; dst = seq_up[k + 1] if k + 1 < len(seq_up) else root
                st.comms.append((("y", src, px), (src, px), "col", [(dst, px)]))
                st.op((dst, px), "add", Nt, [("y", dst, px), ("y", src, px)], [("y", dst, px)])
            step_list.append(st)
    if strategy in ("wl_twotree", "chain"):
        g = groups if strategy == "wl_twotree" else 1
        gsize = h // g
        roots = [gi * gsize + gsize // 2 for gi in range(g)]
        col_root = h // 2
        # phase 1: every column, every group, in parallel -> steps must be merged across columns/groups
        per_col_steps = {}
        for px in range(w):
            for gi in range(g):
                members = list(range(gi * gsize, (gi + 1) * gsize)); tmp = []
                reduce_segment(members, roots[gi], px, tmp)
                per_col_steps.setdefault(("p1", gi), {})[px] = tmp
        # merge: step k of phase 1 = union over columns and groups
        L1 = max(len(v2) for v in per_col_steps.values() for v2 in v.values())
        for k in range(L1):
            st = Step()
            for key, cols in per_col_steps.items():
                for px, tmp in cols.items():
                    if k < len(tmp): st.comms += tmp[k].comms; [st.op(pe, *o) for pe, ops in tmp[k].ops.items() for o in ops]
            steps.append(st)
        if g > 1:
            per_col = {}
            for px in range(w):
                tmp = []; reduce_segment(roots, col_root if col_root in roots else roots[len(roots) // 2], px, tmp); per_col[px] = tmp
            L2 = max(len(v) for v in per_col.values())
            for k in range(L2):
                st = Step()
                for px, tmp in per_col.items():
                    if k < len(tmp): st.comms += tmp[k].comms; [st.op(pe, *o) for pe, ops in tmp[k].ops.items() for o in ops]
                steps.append(st)
            final_root = col_root if col_root in roots else roots[len(roots) // 2]
        else:
            final_root = col_root
    elif strategy == "tree":
        s = 0; final_root = 0
        while (1 << s) < h:
            st = Step()
            for px in range(w):
                for py in range(h):
                    if (py >> s) & 1 and py % (1 << s) == 0:
                        dst = py - (1 << s)
                        st.comms.append((("y", py, px), (py, px), "col", [(dst, px)]))
                        st.op((dst, px), "add", Nt, [("y", dst, px), ("y", py, px)], [("y", dst, px)])
            steps.append(st); s += 1
    else:
        raise ValueError(strategy)
    S = DFSchedule(h, w, 1, home, initial, steps, required, name=f"gemv {strategy} M={M} N={N} g={groups}")
    S.block_words = lambda blk: Mt * Nt if blk[0] == "W" else (Mt if blk[0] == "x" else Nt)
    S.gemv = (Mt, Nt, final_root)
    return S


# ---------------------------------------------------------------------------- rank-1 (unblocked) Cholesky, official layout
def chol_rank1(P, n):
    """The Cerebras csl-examples cholesky strategy in the dataflow IR: static triangular layout (PE (py, px), px <= py,
    holds tile A[py*Nt:(py+1)*Nt, px*Nt:(px+1)*Nt]), n = P*Nt outer iterations, one column each:
      iteration j (diagonal tile (d, d), d = j // Nt, local column jl = j % Nt):
        pivot : the diagonal PE sets L[jl,jl] = sqrt(a) and scales its column segment below jl  -> block ("l", j, d)
        piv   : the 1-word pivot goes down column d; PEs (py > d, d) scale their segment     -> block ("l", j, py)
        east  : every (py, d) multicasts ("l", j, py) east along row py to the tiles (py, px), d <= px <= py
        south : every diagonal PE (px, px), px >= d, multicasts ("l", j, px) down column px to (py > px, px)
        ger   : every tile (py, px) with py >= px >= d does A -= l_py (x) l_px   (entries <= jl of a segment are 0,
                so finished rows/columns are untouched)
    Blocks: tiles ("T", py, px) Nt*Nt words; segments ("l", j, py) Nt words; pivots ("piv", j) 1 word."""
    Nt = n // P
    def home(blk):
        if blk[0] == "T": return (blk[1], blk[2])
        if blk[0] == "l": return (blk[2], blk[1] // Nt)
        return (blk[1] // Nt, blk[1] // Nt)
    initial = {("T", py, px) for py in range(P) for px in range(py + 1)}
    steps, required = [], set()
    for j in range(n):
        d, jl = j // Nt, j % Nt
        s1, s2, s3, s4, s5 = Step(), Step(), Step(), Step(), Step()
        pd = (d, d)
        s1.op(pd, "pivot", 2 * Nt, [("T", d, d)], [("l", j, d), ("piv", j)])
        required.add((pd, "pivot", ("l", j, d)))
        below = [(py, d) for py in range(d + 1, P)]
        if below:
            s2.cast(("piv", j), pd, "col", below)
            for py in range(d + 1, P):
                s2.op((py, d), "scale", Nt, [("T", py, d), ("piv", j)], [("l", j, py)])
                required.add(((py, d), "scale", ("l", j, py)))
        for py in range(d, P):
            dests = [(py, px) for px in range(d + 1, py + 1)]
            if dests: s3.cast(("l", j, py), (py, d), "row", dests)
        for px in range(d, P):
            dests = [(py, px) for py in range(px + 1, P)]
            if dests: s4.cast(("l", j, px), (px, px), "col", dests)
        for py in range(d, P):
            for px in range(d, py + 1):
                s5.op((py, px), "ger", 2 * Nt * Nt, [("T", py, px), ("l", j, py), ("l", j, px)], [("T", py, px)])
        steps += [s for s in (s1, s2, s3, s4, s5) if s.comms or s.ops]
    S = DFSchedule(P, P, Nt, home, initial, steps, required, name=f"chol_rank1 n={n} Nt={Nt} (official strategy)")
    S.block_words = lambda blk: Nt * Nt if blk[0] == "T" else (Nt if blk[0] == "l" else 1)
    S.rank1 = Nt
    return S


# =====================================================================================================
# 2026-11-24: iteration, stencils, static permutations
# =====================================================================================================
# repeat: a schedule may declare that steps[body_start:] form a loop body executed T times.  Blocks are
# updated in place across iterations (an op with the same block in ins and outs).  verify() of a repeated
# schedule checks unroll(2) so cross-iteration dependencies are exercised; cost models price the STEADY
# STATE (simulate k+1 and k iterations and difference them: steady_cost()).

def set_repeat(S: "DFSchedule", body_start: int, T: int):
    S.repeat = (body_start, T)
    return S


def unroll(S: "DFSchedule", k: int) -> "DFSchedule":
    """flat schedule with the loop body repeated k times (block names reused: in-place updates)"""
    rep = getattr(S, "repeat", None)
    if rep is None: return S
    b0, T = rep
    steps = list(S.steps[:b0])
    for _ in range(k): steps += [Step(list(st.comms), {pe: list(ops) for pe, ops in st.ops.items()}, list(st.casts)) for st in S.steps[b0:]]
    U = DFSchedule(S.h, S.w, S.b, S.home, set(S.initial), steps, set(S.required), name=f"{S.name} x{k}")
    for a in ("block_words", "gemv", "tree", "rank1", "stencil", "shapes", "tiles", "tile_of", "tile_cost", "op_cycles", "shape_of", "tile_key", "final_at"):
        if hasattr(S, a): setattr(U, a, getattr(S, a))
    return U


def steady_cost(S: "DFSchedule", cost_fn) -> float:
    """per-iteration cost in steady state under any cost function of a flat schedule"""
    rep = getattr(S, "repeat", None)
    if rep is None: return cost_fn(S)
    return cost_fn(unroll(S, 3)) - cost_fn(unroll(S, 2))


def stencil_2d(h: int, w: int, Ny: int, Nx: int, T: int, name: str = "", diag: bool = False) -> "DFSchedule":
    if diag: return stencil9_2d(h, w, Ny, Nx, T, name)
    """Jacobi 5-point iteration u <- 1/4 (u_N + u_S + u_W + u_E) on an Ny x Nx field (row-major), Dirichlet
    zero boundary, PE (py, px) owns the bx x by tile (bx = Ny/h rows, by = Nx/w columns).
    Blocks per PE: u (bx*by), tmp (bx*by scratch), 4 strips it SENDS: rowtop/rowbot (by words), colleft/colright
    (bx words).  A PE's stencil op reads the strips its neighbours sent, which keep the sender's name:
    ("rowtop", py+1, px) is the top row of the tile below = this PE's south halo.  Boundary PEs own
    zero-initialised ghost strips with out-of-grid indices.  Body per iteration: step A 'halo' extracts the
    4 strips; step B sends them one hop and runs 'stencil'."""
    bx, by = Ny // h, Nx // w
    assert bx * h == Ny and by * w == Nx and bx >= 2 and by >= 2
    def home(blk):
        kind, py, px = blk
        return (min(max(py, 0), h - 1), min(max(px, 0), w - 1))      # ghost strips live at the boundary PE
    initial = set()
    for py in range(h):
        for px in range(w):
            initial |= {("u", py, px), ("tmp", py, px)}
            # ghost strips for missing neighbours (zero, never updated)
            if py == 0: initial.add(("rowbot", -1, px))
            if py == h - 1: initial.add(("rowtop", h, px))
            if px == 0: initial.add(("colright", py, -1))
            if px == w - 1: initial.add(("colleft", py, w))
    A = Step(); B = Step()
    for py in range(h):
        for px in range(w):
            A.op((py, px), "halo", 2 * (bx + by), [("u", py, px)], [("rowtop", py, px), ("rowbot", py, px), ("colleft", py, px), ("colright", py, px)])
            if py > 0: B.comms.append((("rowtop", py, px), (py, px), "col", [(py - 1, px)]))
            if py < h - 1: B.comms.append((("rowbot", py, px), (py, px), "col", [(py + 1, px)]))
            if px > 0: B.comms.append((("colleft", py, px), (py, px), "row", [(py, px - 1)]))
            if px < w - 1: B.comms.append((("colright", py, px), (py, px), "row", [(py, px + 1)]))
            # inputs: north halo = rowbot of the tile above, south = rowtop of the tile below, west = colright of the left tile, east = colleft of the right tile
            B.op((py, px), "stencil", 5 * bx * by, [("u", py, px), ("tmp", py, px), ("rowbot", py - 1, px), ("rowtop", py + 1, px), ("colright", py, px - 1), ("colleft", py, px + 1)], [("u", py, px)])
    S = DFSchedule(h, w, 1, home, initial, [A, B], set(), name=name or f"jacobi5 {Ny}x{Nx} on {h}x{w}, T={T}")
    S.block_words = lambda blk: bx * by if blk[0] in ("u", "tmp") else (by if blk[0].startswith("row") else bx)
    S.stencil = (bx, by)
    S.shapes = {"u": (bx, by), "tmp": (bx, by), "rowtop": (by,), "rowbot": (by,), "colleft": (bx,), "colright": (bx,)}   # for tilegen instances
    set_repeat(S, 0, T)
    return S


def stencil_col(h: int, w: int, Z: int, T: int, name: str = "") -> "DFSchedule":
    """the OTHER mapping of a stencil (2026-11-26): one grid point per PE in x, y and the z axis as a vector on the
    PE -- the mapping of csl-examples 25-pt-stencil and of EPCC's wse-stencil (`loop-kernel`: 3D 6-neighbour
    Jacobi  u <- 1/6 (u_N + u_S + u_W + u_E + u_up + u_down), zero Dirichlet boundary on all six faces).
    Field h x w x Z; PE (py, px) owns the column u[py, px, :] (Z words) and a second column tmp.  Halo exchange =
    send the WHOLE column to the four neighbours (no strip extraction: the column is the halo).  To keep the
    in-place hazard out (a PE must not overwrite u while its send of u is in flight) the body is TWO half-steps:
      step 1  send u to N/S/W/E;   tmp <- 1/6 (u_N + u_S + u_W + u_E + shift_up(u) + shift_down(u))
      step 2  send tmp;            u   <- the same from tmp
    so the body does two Jacobi iterations and T must be even.  Boundary PEs own zero ghost columns with
    out-of-grid indices ((u, -1, px) ...), exactly like stencil_2d's ghost strips."""
    assert T % 2 == 0, "stencil_col: T must be even (the loop body is two iterations, u -> tmp -> u)"
    def home(blk):
        kind, py, px = blk
        return (min(max(py, 0), h - 1), min(max(px, 0), w - 1))
    initial = set()
    for py in range(h):
        for px in range(w):
            initial |= {("u", py, px), ("tmp", py, px)}
            for nm in ("u", "tmp"):
                if py == 0: initial.add((nm, -1, px))
                if py == h - 1: initial.add((nm, h, px))
                if px == 0: initial.add((nm, py, -1))
                if px == w - 1: initial.add((nm, py, w))
    steps = []
    for src, dst in (("u", "tmp"), ("tmp", "u")):
        st = Step()
        for py in range(h):
            for px in range(w):
                if py > 0: st.comms.append(((src, py, px), (py, px), "col", [(py - 1, px)]))
                if py < h - 1: st.comms.append(((src, py, px), (py, px), "col", [(py + 1, px)]))
                if px > 0: st.comms.append(((src, py, px), (py, px), "row", [(py, px - 1)]))
                if px < w - 1: st.comms.append(((src, py, px), (py, px), "row", [(py, px + 1)]))
                # kernel argument order: out, in, n (column above = py-1), s, w, e
                st.op((py, px), "stencil_col", 7 * Z, [(src, py, px), (src, py - 1, px), (src, py + 1, px), (src, py, px - 1), (src, py, px + 1)], [(dst, py, px)])
        steps.append(st)
    S = DFSchedule(h, w, 1, home, initial, steps, set(), name=name or f"jacobi6 column-per-PE {h}x{w}x{Z}, T={T}")
    S.block_words = lambda blk: Z
    S.shapes = {"u": (Z,), "tmp": (Z,)}
    S.stencil = (Z,)
    set_repeat(S, 0, T // 2)
    return S


def transpose_2d(h: int, w: int, b: int, name: str = "") -> "DFSchedule":
    """C = A^T for a square grid: block (i, j) at PE (i, j) goes to PE (j, i) along an L-shaped static route
    (axis '2d': row first, then column; lowered by expand_df.expand_dataflow_segments)."""
    assert h == w
    def home(blk): return (blk[1], blk[2])
    initial = {("A", i, j) for i in range(h) for j in range(w)}
    st = Step()
    for i in range(h):
        for j in range(w):
            if i != j: st.comms.append((("A", i, j), (i, j), "2d", [(j, i)]))
            st.op((j, i), "transpose", b * b, [("A", i, j)], [("At", j, i)])
    S = DFSchedule(h, w, b, home, initial, [st], {((j, i), "transpose", ("At", j, i)) for i in range(h) for j in range(w)}, name=name or f"transpose {h}x{w} b={b}")
    S.block_words = lambda blk: b * b
    return S


def fft_1d(P: int, n: int, name: str = "") -> "DFSchedule":
    """radix-2 FFT of n points over a line of P PEs (P a power of two), each PE holding n/P points, with the
    log2(P) cross-PE butterfly stages done by block exchange with the partner at distance 2^s (the local
    log2(n/P) stages are inside the 'fft_local' op).  Cost-model object only: no kernel is generated yet."""
    import math
    L = int(math.log2(P)); assert 2 ** L == P
    m = n // P
    def home(blk): return (0, blk[1])
    initial = {("x", i) for i in range(P)}
    steps = [Step()]
    for i in range(P): steps[0].op((0, i), "fft_local", int(5 * m * max(1, math.log2(m))), [("x", i)], [("x", i)])
    for s in range(L):
        st = Step(); d = 2 ** s
        for i in range(P):
            p = i ^ d
            st.comms.append((("x", i), (0, i), "row", [(0, p)]))
        for i in range(P):
            p = i ^ d
            st.op((0, i), "butterfly", 6 * m, [("x", i), ("x", p)], [("x", i)])
        steps.append(st)
    S = DFSchedule(1, P, 1, home, initial, steps, set(), name=name or f"fft n={n} on {P} PEs")
    S.block_words = lambda blk: 2 * m      # complex: 2 words per point
    return S


_verify_flat = DFSchedule.verify
def _verify_repeat(self):
    if getattr(self, "repeat", None) is not None:
        return _verify_flat(unroll(self, 2))
    return _verify_flat(self)
DFSchedule.verify = _verify_repeat


def stencil9_2d(h: int, w: int, Ny: int, Nx: int, T: int, name: str = "") -> "DFSchedule":
    """9-point (8-neighbour average) iteration with the classic TWO-PHASE halo exchange: phase 1 sends the left/right
    columns (bx words) to the row neighbours; phase 2 builds the top/bottom rows EXTENDED by the endpoints of the
    halos just received (by+2 words: [corner, row, corner]) and sends them to the column neighbours.  The diagonal
    values thus travel two axis-aligned hops and no PE needs more than 4 receive colors (the 6-queue rule would
    reject 8 direct diagonal+axis sends).  Body: 4 steps."""
    bx, by = Ny // h, Nx // w
    assert bx * h == Ny and by * w == Nx and bx >= 3 and by >= 3
    def home(blk):
        kind, py, px = blk
        return (min(max(py, 0), h - 1), min(max(px, 0), w - 1))
    initial = set()
    for py in range(h):
        for px in range(w):
            initial |= {("u", py, px), ("tmp", py, px)}
            if py == 0: initial.add(("rowbotx", -1, px))
            if py == h - 1: initial.add(("rowtopx", h, px))
            if px == 0: initial.add(("colright", py, -1))
            if px == w - 1: initial.add(("colleft", py, w))
    A1, B1, A2, B2 = Step(), Step(), Step(), Step()
    for py in range(h):
        for px in range(w):
            A1.op((py, px), "halo_ew", 2 * bx, [("u", py, px)], [("colleft", py, px), ("colright", py, px)])
            if px > 0: B1.comms.append((("colleft", py, px), (py, px), "row", [(py, px - 1)]))
            if px < w - 1: B1.comms.append((("colright", py, px), (py, px), "row", [(py, px + 1)]))
            A2.op((py, px), "halo_ns", 2 * (by + 2), [("u", py, px), ("colright", py, px - 1), ("colleft", py, px + 1)], [("rowtopx", py, px), ("rowbotx", py, px)])
            if py > 0: B2.comms.append((("rowtopx", py, px), (py, px), "col", [(py - 1, px)]))
            if py < h - 1: B2.comms.append((("rowbotx", py, px), (py, px), "col", [(py + 1, px)]))
            B2.op((py, px), "stencil9", 9 * bx * by, [("u", py, px), ("tmp", py, px), ("rowbotx", py - 1, px), ("rowtopx", py + 1, px), ("colright", py, px - 1), ("colleft", py, px + 1)], [("u", py, px)])
    S = DFSchedule(h, w, 1, home, initial, [A1, B1, A2, B2], set(), name=name or f"jacobi9 {Ny}x{Nx} on {h}x{w}, T={T}")
    S.block_words = lambda blk: bx * by if blk[0] in ("u", "tmp") else (by + 2 if blk[0].startswith("row") else bx)
    S.stencil = (bx, by); S.stencil9 = True
    set_repeat(S, 0, T)
    return S

# ---------------------------------------------------------------------------- IR2 serialisation (2026-11-25)
def to_dict(S: "DFSchedule") -> dict:
    """The mapping IR as plain data: the 'steps x PEs' table plus placement.  Blocks are written "name_i_j",
    PEs "row,col".  This is the object the cost model prices and the lowering consumes; nothing is lost except
    Python callables (home is tabulated for every block that appears)."""
    bname = lambda b: "_".join(map(str, b))
    pename = lambda pe: f"{pe[0]},{pe[1]}"
    blocks = set(S.initial)
    for st in S.steps:
        for blk, src, axis, dests in st.comms: blocks.add(blk)
        for pe, ops in st.ops.items():
            for name, flops, ins, outs in ops: blocks |= set(ins) | set(outs)
    out = {"name": S.name, "grid": [S.h, S.w], "tile_side": S.b,
           "blocks": {bname(b): {"home": _home_or_none(S, b, pename), "words": S.words_of(b), "initial": b in S.initial} for b in sorted(blocks, key=str)},
           "steps": []}
    for si, st in enumerate(S.steps):
        d = {"step": si,
             "comms": [{"block": bname(blk), "from": pename(src), "axis": axis, "to": [pename(d_) for d_ in dests]} for blk, src, axis, dests in st.comms],
             "ops": {pename(pe): [{"kernel": name, "in": [bname(b) for b in ins], "out": [bname(b) for b in outs], "flops": flops} for name, flops, ins, outs in ops] for pe, ops in st.ops.items()}}
        out["steps"].append(d)
    rep = getattr(S, "repeat", None)
    if rep is not None: out["repeat"] = {"body_from_step": rep[0], "iterations": rep[1]}
    if hasattr(S, "tile_of"): out["tile_instances"] = sorted(set(S.tile_of.values()))
    return out


def _home_or_none(S, b, pename):
    try: return pename(S.home(b))
    except Exception: return None          # a produced block whose constructor tabulates homes for inputs only


def to_text(S: "DFSchedule") -> str:
    """the same table, one line per step, for reading"""
    bname = lambda b: "_".join(map(str, b))
    lines = [f"# IR2 mapping: {S.name}   grid {S.h}x{S.w}   tile side {S.b}",
             "# placement (home of the initial blocks): " + ", ".join(f"{bname(b)}@{S.home(b)}" for b in sorted(S.initial, key=str))]
    for si, st in enumerate(S.steps):
        lines.append(f"step {si}:")
        for blk, src, axis, dests in st.comms:
            lines.append(f"    comm  {bname(blk):10s} {src} --{axis}--> {sorted(dests)}   ({S.words_of(blk)} words x {len(dests)})")
        for pe, ops in sorted(st.ops.items()):
            for name, flops, ins, outs in ops:
                lines.append(f"    op    {pe}  {name}({', '.join(bname(b) for b in ins)}) -> {', '.join(bname(b) for b in outs)}")
    return "\n".join(lines)

def to_svg(S: "DFSchedule", lane_w: int = 164, step_h: int = 64, labels: bool = True, only_used: bool = True, lang: str = "en") -> str:
    """The mapping IR as a space-time diagram: one lane per PE (columns), one row per step (top to bottom); an op
    is a node in its PE's lane at its step, a communication is an arrow from the sender's lane to each receiver's
    lane at the step it is posted.  This is the picture of the 'steps x PEs' table: the same DAG as IR1, with
    every node pinned to a PE and every edge that crosses lanes made explicit (that is exactly what IR2 adds)."""
    bname = lambda b: "_".join(map(str, b))
    pes = sorted({pe for st in S.steps for pe in st.ops} | {src for st in S.steps for (blk, src, axis, dests) in st.comms} | {d for st in S.steps for (blk, src, axis, dests) in st.comms for d in dests}) if only_used else [(i, j) for i in range(S.h) for j in range(S.w)]
    col = {pe: k for k, pe in enumerate(pes)}
    L, T = 70, 44
    W = L + lane_w * len(pes) + 20; H = T + step_h * len(S.steps) + 30
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="IR2 space-time diagram of {S.name}"><defs><marker id="ahst" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>']
    hdr = {"en": ("PE lanes", "step"), "zh": ("PE 泳道", "步")}[lang]
    for pe, k in col.items():
        x = L + k * lane_w
        o.append(f'<rect x="{x}" y="{T}" width="{lane_w - 6}" height="{H - T - 20}" fill="var(--code)" opacity="0.35"/>')
        o.append(f'<text x="{x + (lane_w - 6) / 2}" y="{T - 14}" text-anchor="middle" class="m" font-weight="600">PE ({pe[0]},{pe[1]})</text>')
    o.append(f'<text x="{L}" y="{T - 30}" class="mu">{hdr[0]} \u2192</text>')
    for si, st in enumerate(S.steps):
        y = T + si * step_h
        o.append(f'<line x1="{L - 4}" y1="{y}" x2="{W - 10}" y2="{y}" stroke="var(--line)" stroke-dasharray="3 3"/>')
        o.append(f'<text x="{L - 10}" y="{y + step_h / 2 + 4}" text-anchor="end" class="m mu">{hdr[1]} {si}</text>')
        # ops: nodes centred in the lane, stacked if several
        for pe, ops in st.ops.items():
            x = L + col[pe] * lane_w + (lane_w - 6) / 2
            n = len(ops)
            for j, (name, flops, ins, outs) in enumerate(ops):
                cy = y + step_h / 2 + (j - (n - 1) / 2) * 22
                o.append(f'<rect x="{x - 66}" y="{cy - 10}" width="132" height="20" rx="10" fill="var(--panel)" stroke="var(--ir1)"/>')
                lab = f'{name}({", ".join(bname(b) for b in ins)})\u2192{", ".join(bname(b) for b in outs)}' if labels else name
                if len(lab) > 22: lab = f'{name} \u2192 {", ".join(bname(b) for b in outs)}'
                o.append(f'<text x="{x}" y="{cy + 4}" text-anchor="middle" font-size="9.5" class="m">{lab}</text>')
        # comms: arrows from the source lane to each destination lane, in the upper part of the row
        for ci, (blk, src, axis, dests) in enumerate(st.comms):
            x0 = L + col[src] * lane_w + (lane_w - 6) / 2; yy = y + 12 + (ci % 3) * 8
            for d in dests:
                x1 = L + col[d] * lane_w + (lane_w - 6) / 2
                o.append(f'<path d="M{x0} {yy} L{x1} {yy}" stroke="var(--ir2)" stroke-width="1.4" fill="none" marker-end="url(#ahst)"/>')
            o.append(f'<text x="{x0 + (6 if dests and col[dests[0]] > col[src] else -6)}" y="{yy - 3}" text-anchor="{"start" if dests and col[dests[0]] > col[src] else "end"}" font-size="9" class="m" style="fill:var(--ir2)">{bname(blk)} ({S.words_of(blk)}w)</text>')
    o.append("</svg>")
    return "\n".join(o)
