"""
stencil_eq.py -- stencil EQUATIONS -> block DAG with halo exchange -> the generic pipeline (2026-11-26).

Until now the stencil carriers were hand templates (dataflow.stencil_2d / stencil9_2d / stencil_col).  This module
derives the dataflow from the equations, so an application is a small spec (what the agent writes): fields, radius,
boundary condition, and a loop BODY of two time steps given as phases.  A phase exchanges the halo of some fields
and then runs one tile update kernel (tilegen expressions over the fields with constant offsets).

    heateq9pt   one field, 9 weights, periodic, ping-pong frames (x -> xB -> x)
    gray-scott  two coupled fields, 9-point Laplacian + pointwise u v^2 reaction + clamps, reflective boundary
    swe         three staggered fields + four static coefficient fields, six phases per two steps, in place

Tile layout: every field tile is a FRAME (bx + 2r) x (by + 2r) with the ghost ring in memory, so an update kernel
reads one array with constant offsets and tilegen vectorises every term (fmuls/fmacs chains, elementwise products).
Halo exchange of a field = three ordinary block ops + two sends (nothing in the lowering/emitters knows this is
a stencil):
    xstrip   west/east interior columns -> strips wsF, esF           (sent along the row)
    fillcols received strips -> ghost columns;  ystrip north/south rows of the full frame width (corners ride
             along) -> strips nsF, ssF                                 (sent along the column)
    fillrows received strips -> ghost rows
Boundary: periodic (torus neighbours), zero (zero ghost strips of out-of-grid PEs), reflect (an edge PE fills its
ghost from its OWN strip).  Block names carry no underscore (the string form is name_i_j).
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler"))
import numpy as np
import tilegen as TG, blockdag as BD, dataflow as DF


# halo exchange form: "views" = send rectangular views of the frame straight into the neighbour's ghost ring
# (dataflow.view_name; no strip copies, two exchange rounds per phase); "strips" = the first form (xstrip/fillcols/
# ystrip/fillrows copy kernels + strip blocks), kept for A/B
HALO = "views"
# PE placement of the logical tile grid (2026-12-06).  "fold": on a periodic axis, logical position i sits on
# physical PE 2i and the second half folds back onto the odd PEs, 2(n-1-i)+1, so every logical neighbour, the
# wrap-around pair included, lies one or two physical hops away and the halo exchange costs the same on any grid
# (model: heat t2 per step 640 on 8x8 through 64x64; the identity placement grows 640 -> 1,141 because the wrap
# halo crosses a whole row or column).  "auto" folds the periodic axes only; "plain" is the identity (batch7-22).
PLACE = __import__("os").environ.get("WL_PLACE", "auto")
assert PLACE in ("auto", "fold", "plain")


def _fold(n):
    """logical index -> physical index of the fold placement on an axis of n PEs"""
    return [2 * i if 2 * i < n else 2 * (n - 1 - i) + 1 for i in range(n)]


def placement(app, h, w):
    """(phys_y, phys_x, log_y, log_x): logical -> physical PE index per axis and its inverse"""
    fold = PLACE == "fold" or (PLACE == "auto" and app.bc == "periodic")
    py_ = _fold(h) if fold else list(range(h)); px_ = _fold(w) if fold else list(range(w))
    ly_ = [0] * h; lx_ = [0] * w
    for i, p in enumerate(py_): ly_[p] = i
    for i, p in enumerate(px_): lx_[p] = i
    return py_, px_, ly_, lx_


BUNDLE_FIELDS = __import__("os").environ.get("WL_BUNDLE_FIELDS", "0") != "0"   # default OFF since 2026-12-03 (WL_BUNDLE_FIELDS=1 restores the batch7-11 form) (2026-12-03: bundle views are mem4d and overflow SS<=16 on the 2.10 compiler); fields exchanged by one phase share one 3-D view per direction (2026-12-02); False = one view per field


class Phase:
    """exchange the halo of `exchange`, then run `update(K, A)` (A: name -> accessor) reading `reads`, writing `writes`"""
    def __init__(self, exchange, update, reads, writes, flops_per_cell=9):
        self.exchange, self.update, self.reads, self.writes, self.flops = list(exchange), update, list(reads), list(writes), flops_per_cell


class StencilApp:
    def __init__(self, name, fields, radius, body, reference, bc="zero", static=(), params=None):
        """fields: time-dependent fields; static: per-PE coefficient fields (frames, never exchanged);
        body: list of Phase for TWO time steps; reference(F, P, t) -> F after one time step (numpy, global arrays)"""
        self.name, self.fields, self.r, self.body, self.reference, self.bc = name, list(fields), radius, body, reference, bc
        self.static = list(static); self.params = params or {}
        assert bc in ("periodic", "zero", "reflect")


# PAIR_SUMS (2026-12-05, batch21): an identity of the linear combination.  Two terms of one field with the same
# coefficient at column offsets +d and -d share the sum  p(i, j) = f(i, j-d) + f(i, j+d), computed once over every
# frame row; the update then reads p at the row offsets.  A symmetric 9-point stencil drops from 9 vector operations
# to 7 (one sum + six terms).  The kernel builder emits both forms and keeps the cheaper one under tilegen.cost
# ("auto"); "off" / "on" force a form.  WL_PAIR_SUMS selects.
PAIR_SUMS = __import__("os").environ.get("WL_PAIR_SUMS", "auto")
_PAIR_ON = [False]                       # set by register_kernels while it builds the factored variant


def linear(K, out, terms):
    """out(i,j) = sum c * f(i+di, j+dj) over the interior as an fmuls + fmacs chain. terms: [(c, accessor, (di, dj))]"""
    if _PAIR_ON[0]: terms = _pair_terms(K, terms)
    for k, (c, f, (di, dj)) in enumerate(terms):
        with K.loop("i", "r", "bx+r"):
            with K.loop("j", "r", "by+r"):
                src = f(f"i+{di}", f"j+{dj}")
                K.assign(out("i", "j"), src * c if k == 0 else out("i", "j") + src * c)


def _pair_terms(K, terms):
    """rewrite (c, f, (di, -d)) + (c, f, (di, +d)) into (c, p, (di, 0)) with p = f(., j-d) + f(., j+d) over all frame
    rows; one p per field and offset d, used by every row di whose two terms share a coefficient (at least two rows)"""
    out, done, nscr = [], set(), 0
    fields = {}
    for t in terms:
        c, f, (di, dj) = t
        if dj != 0: fields.setdefault((id(f), abs(dj)), []).append(t)
    for (fid, d), v in fields.items():
        rows = []
        for di in sorted({x[2][0] for x in v}):
            m = [x for x in v if x[2][0] == di and x[2][1] == -d]; p_ = [x for x in v if x[2][0] == di and x[2][1] == d]
            if len(m) == 1 and len(p_) == 1 and m[0][0] == p_[0][0]: rows.append((di, m[0], p_[0]))
        if len(rows) < 2: continue
        f = v[0][1]; p = K.scratch(f"pp{nscr}", (K.dims["R"], K.dims["C"])); nscr += 1
        with K.loop("i", 0, "R"):
            with K.loop("j", "r", "by+r"): K.assign(p("i", "j"), f("i", f"j-{d}") + f("i", f"j+{d}"))
        for di, m, p_ in rows: out.append((m[0], p, (di, 0))); done.update((id(m), id(p_)))
    return out + [t for t in terms if id(t) not in done]


def interior(K, fn):
    """run fn() inside the interior double loop (one statement group)"""
    with K.loop("i", "r", "bx+r"):
        with K.loop("j", "r", "by+r"): fn()


# ----------------------------------------------------------------------------------------------- kernels
def register_kernels(app, bx, by):
    r = app.r; d = {"bx": bx, "by": by, "r": r, "R": bx + 2 * r, "C": by + 2 * r}
    def k_xstrip(shapes):
        K = TG.Kernel(f"{app.name}_xstrip_{bx}x{by}", {"ws": 2, "es": 2, "x": 2}, d); ws, es, x = (K.A(a) for a in ("ws", "es", "x"))
        with K.loop("j", 0, "r"):                                                      # j outer: the vector runs down a column
            with K.loop("i", 0, "bx"): K.assign(ws("i", "j"), x("i+r", "j+r"))
        with K.loop("j", 0, "r"):
            with K.loop("i", 0, "bx"): K.assign(es("i", "j"), x("i+r", "j+by"))
        return K
    def k_fillcols(shapes):
        K = TG.Kernel(f"{app.name}_fillcols_{bx}x{by}", {"x": 2, "ew": 2, "we": 2}, d); x, ew, we = (K.A(a) for a in ("x", "ew", "we"))
        with K.loop("j", 0, "r"):
            with K.loop("i", 0, "bx"): K.assign(x("i+r", "j"), ew("i", "j"))                 # west ghost <- west neighbour's east strip
        with K.loop("j", 0, "r"):
            with K.loop("i", 0, "bx"): K.assign(x("i+r", "j+by+r"), we("i", "j"))            # east ghost <- east neighbour's west strip
        return K
    def k_ystrip(shapes):
        K = TG.Kernel(f"{app.name}_ystrip_{bx}x{by}", {"ns": 2, "ss": 2, "x": 2}, d); ns, ss, x = (K.A(a) for a in ("ns", "ss", "x"))
        with K.loop("i", 0, "r"):
            with K.loop("j", 0, "C"): K.assign(ns("i", "j"), x("i+r", "j"))
        with K.loop("i", 0, "r"):
            with K.loop("j", 0, "C"): K.assign(ss("i", "j"), x("i+bx", "j"))
        return K
    def k_fillrows(shapes):
        K = TG.Kernel(f"{app.name}_fillrows_{bx}x{by}", {"x": 2, "sn": 2, "nss": 2}, d); x, sn, nss = (K.A(a) for a in ("x", "sn", "nss"))
        with K.loop("i", 0, "r"):
            with K.loop("j", 0, "C"): K.assign(x("i", "j"), sn("i", "j"))                   # north ghost <- north neighbour's south strip
        with K.loop("i", 0, "r"):
            with K.loop("j", 0, "C"): K.assign(x("i+bx+r", "j"), nss("i", "j"))             # south ghost <- south neighbour's north strip
        return K
    def k_reflect(sides):                               # edge PE under reflect: the missing sides' ghosts <- own interior edges (one kernel per side set)
        def k(shapes):
            K = TG.Kernel(f"{app.name}_reflect{sides}_{bx}x{by}", {"x": 2}, d); x = K.A("x")
            if "W" in sides:
                with K.loop("j", 0, "r"):
                    with K.loop("i", 0, "bx"): K.assign(x("i+r", "j"), x("i+r", "j+r"))
            if "E" in sides:
                with K.loop("j", 0, "r"):
                    with K.loop("i", 0, "bx"): K.assign(x("i+r", "j+by+r"), x("i+r", "j+by"))
            if "N" in sides:
                with K.loop("i", 0, "r"):
                    with K.loop("j", 0, "C"): K.assign(x("i", "j"), x("i+r", "j"))
            if "S" in sides:
                with K.loop("i", 0, "r"):
                    with K.loop("j", 0, "C"): K.assign(x("i+bx+r", "j"), x("i+bx", "j"))
            return K
        return k
    names = {f"{app.name}_xstrip": k_xstrip, f"{app.name}_fillcols": k_fillcols, f"{app.name}_ystrip": k_ystrip, f"{app.name}_fillrows": k_fillrows,
             **{f"{app.name}_reflect{sd}": k_reflect(sd) for sd in ("W", "E", "WE", "N", "S", "NS")}}
    for k, ph in enumerate(app.body):
        def mk(ph=ph, k=k):
            def k_update(shapes):
                def make(pair):
                    arrays = {}
                    for f in ph.writes: arrays[f"o{f}"] = 2
                    for f in ph.reads:
                        if f not in ph.writes: arrays[f"i{f}"] = 2                    # an in-place field is one array (o == i)
                    K = TG.Kernel(f"{app.name}_update{k}_{bx}x{by}", arrays, d)
                    K.flat_halo = True    # the update writes the interior; the sweep's extra writes land in the output frame's halo cells, overwritten by the next exchange (tilegen.FLAT_2D)
                    A = {f"o{f}": K.A(f"o{f}") for f in ph.writes}; A.update({f"i{f}": (K.A(f"o{f}") if f in ph.writes else K.A(f"i{f}")) for f in ph.reads})
                    _PAIR_ON[0] = pair
                    try: ph.update(K, A)
                    finally: _PAIR_ON[0] = False
                    K.shapes = [(bx + 2 * r, by + 2 * r)] * len(K.args())     # frames: the strides the cost comparison needs
                    return K
                if PAIR_SUMS == "off": return make(False)
                if PAIR_SUMS == "on": return make(True)
                K0, K1 = make(False), make(True)
                if not K1.tmp: return K0                                         # no pair in this update
                c0 = min(TG.cost_form(K0, "vector"), TG.cost_form(K0, "scalar")); c1 = min(TG.cost_form(K1, "vector"), TG.cost_form(K1, "scalar"))
                return K1 if c1 < c0 else K0
            return k_update
        names[f"{app.name}_update{k}"] = mk()
    TG.LIBRARY.update(names)
    return list(names)


# ----------------------------------------------------------------------------------------------- DAG
def _blocks(app):
    """all block NAMES: field frames (f and the ping-pong copy fB), static frames, strips per exchanged field"""
    frames = list(app.fields) + [f + "B" for f in app.fields] + list(app.static)
    strips = [f"{sfx}{f}" for f in app.fields for sfx in ("ws", "es", "ns", "ss")] + [f"{sfx}{f}B" for f in app.fields for sfx in ("ws", "es", "ns", "ss")]
    return frames, strips


def build(app, h, w, bx, by, T):
    assert T % 2 == 0, "T must be even (the body is two time steps)"
    r = app.r; R, C = bx + 2 * r, by + 2 * r
    names = register_kernels(app, bx, by)
    frames, strips = _blocks(app)
    PY_, PX_, LY_, LX_ = placement(app, h, w)
    folded = PY_ != list(range(h)) or PX_ != list(range(w))
    g = BD.BlockDAG(f"{app.name} {h}x{w} tiles {bx}x{by} r={r} {app.bc} T={T}" + (" fold" if folded else ""))
    def nbr(py, px, dy, dx):
        """physical PE of the logical neighbour (dy, dx) of physical PE (py, px); blocks are keyed by physical PE"""
        y, x = LY_[py] + dy, LX_[px] + dx
        if app.bc == "periodic": return (PY_[y % h], PX_[x % w])
        return (PY_[y], PX_[x]) if 0 <= y < h and 0 <= x < w else None
    ghosts = set()
    for py in range(h):
        for px in range(w):
            for f in frames + strips: g.input((f, py, px))
            if app.bc == "zero" and HALO == "strips":
                for f in app.fields:
                    for src in (f, f + "B"):
                        if px == 0: ghosts.add((f"es{src}", py, -1))
                        if px == w - 1: ghosts.add((f"ws{src}", py, w))
                        if py == 0: ghosts.add((f"ss{src}", -1, px))
                        if py == h - 1: ghosts.add((f"ns{src}", h, px))
    for gh in ghosts: g.input(gh)
    def exchange_views(fields):
        """two rounds: column views (interior columns -> neighbours' ghost columns), then row views of the full
        frame width (ghost corners ride along) -> ghost rows.  'view' at the sender and 'land' at the receiver are
        zero-cost ops that emit nothing: the send reads the frame through a 2-D DSD, the receive lands into it.
        `fields` is the BUNDLE exchanged together (BUNDLE_FIELDS, 2026-12-02): the frames lie consecutively in the
        store and one 3-D view moves the same rectangle of all of them, so a two-field round is 4 transfers, not 8."""
        f = fields[0]; nf = len(fields); fs = R * C if nf > 1 else 0
        V = lambda base, r0, nr, c0, nc, r1, c1: DF.view_name(base, r0, nr, c0, nc, r1, c1, nf, fs)
        FB = lambda py, px: [(x, py, px) for x in fields]
        # reflect BEFORE the round's views and lands (phase fusion, 2026-12-02): after the land it was a second writer of
        # the frame at the same level, which the DAG's WAW rule serialised into one more level and one more segment;
        # before them it is a compute in the segment of the previous update, and the land follows it
        if app.bc == "reflect":
            for py in range(h):
                for px in range(w):
                    W, E = nbr(py, px, 0, -1), nbr(py, px, 0, 1)
                    sides = ("W" if W is None else "") + ("E" if E is None else "")
                    for x in fields:
                        if sides: g.op(f"{app.name}_reflect{sides}", [(x, py, px)], [(x, py, px)], bx * r * len(sides))
        for py in range(h):
            for px in range(w):
                W, E = nbr(py, px, 0, -1), nbr(py, px, 0, 1)
                # east view: my interior columns by..by+r -> east neighbour's west ghost (cols 0..r); west view likewise
                if E and E != (py, px): g.op("view", FB(py, px), [(V(f, r, bx, by, r, r, 0), py, px)], 0)
                if W and W != (py, px): g.op("view", FB(py, px), [(V(f, r, bx, r, r, r, by + r), py, px)], 0)
        for py in range(h):
            for px in range(w):
                W, E = nbr(py, px, 0, -1), nbr(py, px, 0, 1)
                # ONE land op per round with every received view as an input (phase fusion, 2026-12-02): two land ops
                # writing the same frame were serialised by the DAG's WAW rule into two levels and four carrier steps
                recv = ([(V(f, r, bx, by, r, r, 0),) + W] if W and W != (py, px) else []) + ([(V(f, r, bx, r, r, r, by + r),) + E] if E and E != (py, px) else [])
                if recv: g.op("land", FB(py, px) + recv, FB(py, px), 0)
        if app.bc == "reflect":
            for py in range(h):
                for px in range(w):
                    Nn, Ss = nbr(py, px, -1, 0), nbr(py, px, 1, 0)
                    sides = ("N" if Nn is None else "") + ("S" if Ss is None else "")
                    for x in fields:
                        if sides: g.op(f"{app.name}_reflect{sides}", [(x, py, px)], [(x, py, px)], r * C * len(sides))
        for py in range(h):
            for px in range(w):
                Nn, Ss = nbr(py, px, -1, 0), nbr(py, px, 1, 0)
                # south view: my interior rows bx..bx+r (full width C) -> south neighbour's north ghost rows 0..r
                if Ss and Ss != (py, px): g.op("view", FB(py, px), [(V(f, bx, r, 0, C, 0, 0), py, px)], 0)
                if Nn and Nn != (py, px): g.op("view", FB(py, px), [(V(f, r, r, 0, C, bx + r, 0), py, px)], 0)
        for py in range(h):
            for px in range(w):
                Nn, Ss = nbr(py, px, -1, 0), nbr(py, px, 1, 0)
                recv = ([(V(f, bx, r, 0, C, 0, 0),) + Nn] if Nn and Nn != (py, px) else []) + ([(V(f, r, r, 0, C, bx + r, 0),) + Ss] if Ss and Ss != (py, px) else [])
                if recv: g.op("land", FB(py, px) + recv, FB(py, px), 0)
    def exchange(f):
        if HALO == "views": return exchange_views([f])
        for py in range(h):
            for px in range(w): g.op(f"{app.name}_xstrip", [(f, py, px)], [(f"ws{f}", py, px), (f"es{f}", py, px)], 2 * bx * r)
        for py in range(h):
            for px in range(w):
                W, E = nbr(py, px, 0, -1), nbr(py, px, 0, 1)
                ew = (f"es{f}",) + W if W else ((f"ws{f}", py, px) if app.bc == "reflect" else (f"es{f}", py, -1))
                we = (f"ws{f}",) + E if E else ((f"es{f}", py, px) if app.bc == "reflect" else (f"ws{f}", py, w))
                g.op(f"{app.name}_fillcols", [(f, py, px), ew, we], [(f, py, px)], 2 * bx * r)
                g.op(f"{app.name}_ystrip", [(f, py, px)], [(f"ns{f}", py, px), (f"ss{f}", py, px)], 2 * r * C)
        for py in range(h):
            for px in range(w):
                Nn, Ss = nbr(py, px, -1, 0), nbr(py, px, 1, 0)
                sn = (f"ss{f}",) + Nn if Nn else ((f"ns{f}", py, px) if app.bc == "reflect" else (f"ss{f}", -1, px))
                nss = (f"ns{f}",) + Ss if Ss else ((f"ss{f}", py, px) if app.bc == "reflect" else (f"ns{f}", h, px))
                g.op(f"{app.name}_fillrows", [(f, py, px), sn, nss], [(f, py, px)], 2 * r * C)
    bundles = set()
    for k, ph in enumerate(app.body):
        if HALO == "views" and BUNDLE_FIELDS and len(ph.exchange) > 1:
            exchange_views(list(ph.exchange)); bundles.add(tuple(ph.exchange))
        else:
            for f in ph.exchange: exchange(f)
        for py in range(h):
            for px in range(w):
                g.op(f"{app.name}_update{k}", [(f, py, px) for f in ph.reads], [(f, py, px) for f in ph.writes], ph.flops * bx * by)
    shapes = {f: (R, C) for f in frames}
    for sname in strips: shapes[sname] = (bx, r) if sname[:2] in ("ws", "es") else (r, C)
    home = lambda blk: (min(max(blk[1], 0), h - 1), min(max(blk[2], 0), w - 1))
    S = BD.schedule(g, h, w, home, 1, name=g.name, shapes=shapes)
    BD.tiles_for(S, names)
    S.zero_init = set(ghosts); S.required = set()
    DF.set_repeat(S, 0, T // 2)
    S.stencil_app = app; S.frame = (bx, by, r); S.halo = HALO; S.bundles = sorted(bundles); S.place = (PY_, PX_, LY_, LX_)
    real = sum(1 for o in g.ops if o.name not in ("view", "land"))
    return S, shapes, {"ops_per_body": real, "halo": HALO, "place": "fold" if folded else "plain", "steps_per_body": len(S.steps), "kernels": {k: round(TG.cost(K)["cycles"]) for k, K in S.tiles.items()}}


# ----------------------------------------------------------------------------------------------- data + check
def mats_for(app, h, w, bx, by, fields0):
    """frames hold the interior tile of the global field (ghost ring zero); static frames likewise; strips zero"""
    r = app.r; R, C = bx + 2 * r, by + 2 * r; _, _, LY_, LX_ = placement(app, h, w)
    def frame(f):
        def get(py, px):
            t = np.zeros((R, C), np.float32)
            if 0 <= py < h and 0 <= px < w:
                ly, lx = LY_[py], LX_[px]; t[r:bx + r, r:by + r] = fields0[f][ly*bx:(ly+1)*bx, lx*by:(lx+1)*by]
            return t
        return get
    m = {}
    for f in app.fields + app.static: m[f] = frame(f)
    for f in app.fields: m[f + "B"] = lambda py, px: np.zeros((R, C), np.float32)
    for f in app.fields:
        for src in (f, f + "B"):
            m[f"ws{src}"] = m[f"es{src}"] = lambda py, px: np.zeros((bx, r), np.float32)
            m[f"ns{src}"] = m[f"ss{src}"] = lambda py, px: np.zeros((r, C), np.float32)
    return m


def reference(app, fields0, T):
    F = {f: fields0[f].astype(np.float32).copy() for f in app.fields + app.static}
    for t in range(T): F = app.reference(F, app.params, t)
    return F


def check_numpy(app, h, w, bx, by, T, fields0):
    """execute the body T/2 times through the tile kernels (tilegen.interpret) and compare with the numpy reference"""
    import make_initial_store as MIS
    S, shapes, info = build(app, h, w, bx, by, T)
    U = DF.unroll(S, T // 2); U.tiles, U.tile_of, U.tile_key, U.shapes = S.tiles, S.tile_of, S.tile_key, S.shapes
    U.zero_init = S.zero_init
    mats = mats_for(app, h, w, bx, by, fields0); val = MIS.run_numpy(U, mats)
    ref = reference(app, fields0, T); r = app.r; _, _, LY_, LX_ = placement(app, h, w)
    err = 0.0
    for f in app.fields:
        for py in range(h):
            for px in range(w):
                ly, lx = LY_[py], LX_[px]
                got = val[(f, py, px)][r:bx + r, r:by + r]; want = ref[f][ly*bx:(ly+1)*bx, lx*by:(lx+1)*by]
                err = max(err, float(np.abs(got - want).max() / (np.abs(want).max() + 1e-30)))
    return err, info, S


def build_package(app, h, w, bx, by, T, fields0, arch, out, mode="segments"):
    import gen_lean, make_initial_store as MIS, check_package as CP
    S, shapes, info = build(app, h, w, bx, by, T)
    mats = mats_for(app, h, w, bx, by, fields0); ref = reference(app, fields0, T); r = app.r; _, _, LY_, LX_ = placement(app, h, w)
    def want(blk):
        f, py, px = blk
        if f in app.fields and 0 <= py < h and 0 <= px < w:
            ly, lx = LY_[py], LX_[px]
            t = np.full((bx + 2 * r, by + 2 * r), np.nan, np.float32); t[r:bx + r, r:by + r] = ref[f][ly*bx:(ly+1)*bx, lx*by:(lx+1)*by]
            return t                                     # NaN = don't care (ghost ring)
        return None
    extra = lambda o, tables, stores, info_: MIS.write_stores(S, mats, want, o, 1, app.name)
    gen_lean.build(S, out, arch, app.name, bx * h, mode=mode, extra=extra)
    json.dump({"app": app.name, "grid": [h, w], "tile": [bx, by], "radius": r, "bc": app.bc, "T": T, "phys_of_logical": S.place[:2], **info}, open(f"{out}/stencil_eq.json", "w"), indent=1)
    return CP.check(out, h, w)


def model_per_step(app, h, w, bx, by):
    import cost_dag as CD
    S, sh, info = build(app, h, w, bx, by, 2)
    U = DF.unroll(S, 1); U.tiles, U.tile_of, U.tile_key, U.shapes, U.op_cycles = S.tiles, S.tile_of, S.tile_key, S.shapes, S.op_cycles
    return CD.simulate(U, 5, 0.5, 5, relay=False, HOP_PT=1, contention=True, SEG=40) / 2, info


# ----------------------------------------------------------------------------------------------- the three apps
def _pad(x, bc):
    """numpy halo of width 1 for the reference: periodic / zero / reflect (edge cell copied)"""
    if bc == "periodic": return np.pad(x, 1, mode="wrap")
    if bc == "zero": return np.pad(x, 1, mode="constant")
    return np.pad(x, 1, mode="edge")


def _lap9(x, W, bc):
    P = _pad(x, bc); n, m = x.shape; y = np.zeros_like(x)
    for (di, dj), c in W.items(): y += np.float32(c) * P[1 + di:1 + di + n, 1 + dj:1 + dj + m]
    return y


def heateq9pt(h_=1.0, D=1.0, dt=1.0 / 64.0):
    """Tungsten projects/heateq9pt: alpha = D dt / (2 h^2); corner alpha/2, edge alpha, centre 1 - 6 alpha; periodic"""
    alpha = 0.5 * D * dt / (h_ * h_); a1, a11, a4 = alpha, 0.5 * alpha, 1.0 - 6.0 * alpha
    W = {(-1, -1): a11, (-1, 0): a1, (-1, 1): a11, (0, -1): a1, (0, 0): a4, (0, 1): a1, (1, -1): a11, (1, 0): a1, (1, 1): a11}
    def upd(src, dst):
        return lambda K, A: linear(K, A[f"o{dst}"], [(c, A[f"i{src}"], off) for off, c in W.items()])
    body = [Phase(["x"], upd("x", "xB"), ["x"], ["xB"]), Phase(["xB"], upd("xB", "x"), ["xB"], ["x"])]
    ref = lambda F, P, t: {"x": _lap9(F["x"], W, "periodic")}
    return StencilApp("heateq9pt", ["x"], 1, body, ref, bc="periodic", params={"alpha": alpha})


def gray_scott(Du=0.64, Dv=0.35, Fr=0.0155, k=0.0505, dt=1.0):
    """Tungsten projects/gray-scott: u' = u + dt (Du lap u - u v^2 + F (1-u)), v' = v + dt (Dv lap v + u v^2 - (F+k) v),
    9-point Laplacian (-1, 0.2, 0.05), reflective boundary, results clamped to [0, 1]"""
    W = {(-1, -1): .05, (-1, 0): .2, (-1, 1): .05, (0, -1): .2, (0, 0): -1.0, (0, 1): .2, (1, -1): .05, (1, 0): .2, (1, 1): .05}
    cDu, cDv, au, av, bu = dt * Du, dt * Dv, 1 - dt * Fr, 1 - dt * (Fr + k), dt * Fr
    def upd(u, v, un, vn):
        def f(K, A):
            U, V, Un, Vn, rr = A[f"i{u}"], A[f"i{v}"], A[f"o{un}"], A[f"o{vn}"], A["orr"]
            linear(K, Un, [(c * cDu, U, off) for off, c in W.items()])          # un = cDu * lap(u)
            linear(K, Vn, [(c * cDv, V, off) for off, c in W.items()])          # vn = cDv * lap(v)
            interior(K, lambda: K.assign(Un("i", "j"), Un("i", "j") + U("i", "j") * au))
            interior(K, lambda: K.assign(Vn("i", "j"), Vn("i", "j") + V("i", "j") * av))
            interior(K, lambda: K.assign(Un("i", "j"), Un("i", "j") + bu))
            interior(K, lambda: K.assign(rr("i", "j"), U("i", "j") * V("i", "j")))       # rr = u v^2 (two elementwise products)
            interior(K, lambda: K.assign(rr("i", "j"), rr("i", "j") * V("i", "j")))
            interior(K, lambda: K.assign(Vn("i", "j"), Vn("i", "j") + rr("i", "j")))
            interior(K, lambda: K.assign(Un("i", "j"), Un("i", "j") - rr("i", "j")))
            def clamp():                                                            # scalar: no vector min/max shape yet
                K.assign(Un("i", "j"), TG.fmax(0.0, TG.fmin(1.0, Un("i", "j"))))
                K.assign(Vn("i", "j"), TG.fmax(0.0, TG.fmin(1.0, Vn("i", "j"))))
            interior(K, clamp)
        return f
    body = [Phase(["u", "v"], upd("u", "v", "uB", "vB"), ["u", "v"], ["uB", "vB", "rr"], 30), Phase(["uB", "vB"], upd("uB", "vB", "u", "v"), ["uB", "vB"], ["u", "v", "rr"], 30)]
    def ref(F, P, t):
        u, v = F["u"], F["v"]; rr = u * v * v
        un = np.float32(cDu) * _lap9(u, W, "reflect") + np.float32(au) * u + np.float32(bu) - rr
        vn = np.float32(cDv) * _lap9(v, W, "reflect") + np.float32(av) * v + rr
        return {"u": np.clip(un, 0, 1).astype(np.float32), "v": np.clip(vn, 0, 1).astype(np.float32)}
    return StencilApp("grayscott", ["u", "v"], 1, body, ref, bc="reflect", static=["rr"])


def swe(g_=9.81, H=100.0, dt=100.0, dx=1e5, f0=1e-4):
    """Tungsten projects/swe: linear shallow water, Arakawa C grid, forward-backward in time.  Our axes: i = row =
    y (north = +i), j = column = x (east = +j).  eta at the cell centre, u on the east face, v on the north face;
    alpha = dt f at the u / v points, mask_u = 0 on the east wall, mask_v = 0 on the north wall (static frames).
    One time step = momentum_u, momentum_v, continuity, each after exchanging what it needs; the second step of the
    body does v before u (the Tungsten ordering).  Updates are in place (each writes only its own cell)."""
    gdx, gdy, hdx, hdy = g_ * dt / dx, g_ * dt / dx, H * dt / dx, H * dt / dx
    def mom_u(K, A):
        eta, u, v, al, mk, uo, tmp = A["ieta"], A["iu"], A["iv"], A["ialu"], A["imku"], A["ou"], A["otmp"]
        def f():
            # tmp = 0.25 alpha (v + v_E + v_S + v_SE)  (E = +j, S = -i);  u' = (u - gdx (eta_E - eta) + tmp) * mask   (u in place)
            K.assign(tmp("i", "j"), v("i", "j") + v("i", "j+1"))
            K.assign(tmp("i", "j"), tmp("i", "j") + v("i-1", "j"))
            K.assign(tmp("i", "j"), tmp("i", "j") + v("i-1", "j+1"))
            K.assign(tmp("i", "j"), tmp("i", "j") * al("i", "j"))
            K.assign(uo("i", "j"), uo("i", "j") + tmp("i", "j") * 0.25)
            K.assign(uo("i", "j"), uo("i", "j") - eta("i", "j+1") * gdx)
            K.assign(uo("i", "j"), uo("i", "j") + eta("i", "j") * gdx)
            K.assign(uo("i", "j"), uo("i", "j") * mk("i", "j"))
        interior(K, f)
    def mom_v(K, A):
        eta, u, v, al, mk, vo, tmp = A["ieta"], A["iu"], A["iv"], A["ialv"], A["imkv"], A["ov"], A["otmp"]
        def f():
            # tmp = 0.25 alpha (u + u_W + u_N + u_NW) (W = -j, N = +i);  v' = (v - gdy (eta_N - eta) - tmp) * mask   (v in place)
            K.assign(tmp("i", "j"), u("i", "j") + u("i", "j-1"))
            K.assign(tmp("i", "j"), tmp("i", "j") + u("i+1", "j"))
            K.assign(tmp("i", "j"), tmp("i", "j") + u("i+1", "j-1"))
            K.assign(tmp("i", "j"), tmp("i", "j") * al("i", "j"))
            K.assign(vo("i", "j"), vo("i", "j") - tmp("i", "j") * 0.25)
            K.assign(vo("i", "j"), vo("i", "j") - eta("i+1", "j") * gdy)
            K.assign(vo("i", "j"), vo("i", "j") + eta("i", "j") * gdy)
            K.assign(vo("i", "j"), vo("i", "j") * mk("i", "j"))
        interior(K, f)
    def cont(K, A):
        u, v, eo = A["iu"], A["iv"], A["oeta"]
        def f():
            # eta' = eta - hdx (u - u_W) - hdy (v - v_S)   (eta in place)
            K.assign(eo("i", "j"), eo("i", "j") - u("i", "j") * hdx)
            K.assign(eo("i", "j"), eo("i", "j") + u("i", "j-1") * hdx)
            K.assign(eo("i", "j"), eo("i", "j") - v("i", "j") * hdy)
            K.assign(eo("i", "j"), eo("i", "j") + v("i-1", "j") * hdy)
        interior(K, f)
    PU = Phase(["eta", "v"], mom_u, ["u", "tmp", "eta", "v", "alu", "mku"], ["u", "tmp"], 12)
    PV = Phase(["u"], mom_v, ["v", "tmp", "eta", "u", "alv", "mkv"], ["v", "tmp"], 12)
    PC = Phase(["v"], cont, ["eta", "u", "v"], ["eta"], 8)
    PV2 = Phase(["eta", "u"], mom_v, ["v", "tmp", "eta", "u", "alv", "mkv"], ["v", "tmp"], 12)
    PU2 = Phase(["v"], mom_u, ["u", "tmp", "eta", "v", "alu", "mku"], ["u", "tmp"], 12)
    PC2 = Phase(["u"], cont, ["eta", "u", "v"], ["eta"], 8)
    body = [PU, PV, PC, PV2, PU2, PC2]
    def ref(F, P, t):
        eta, u, v, alu, alv, mku, mkv = (F[k].copy() for k in ("eta", "u", "v", "alu", "alv", "mku", "mkv"))
        def mu(eta, u, v):
            Pe, Pv = _pad(eta, "zero"), _pad(v, "zero"); n, m = u.shape
            vbar = 0.25 * (v + Pv[1:1+n, 2:2+m] + Pv[0:n, 1:1+m] + Pv[0:n, 2:2+m])
            return ((u - np.float32(gdx) * (Pe[1:1+n, 2:2+m] - eta) + alu * vbar) * mku).astype(np.float32)
        def mv(eta, u, v):
            Pe, Pu = _pad(eta, "zero"), _pad(u, "zero"); n, m = v.shape
            ubar = 0.25 * (u + Pu[1:1+n, 0:m] + Pu[2:2+n, 1:1+m] + Pu[2:2+n, 0:m])
            return ((v - np.float32(gdy) * (Pe[2:2+n, 1:1+m] - eta) - alv * ubar) * mkv).astype(np.float32)
        def co(eta, u, v):
            Pu, Pv = _pad(u, "zero"), _pad(v, "zero"); n, m = eta.shape
            return (eta - np.float32(hdx) * (u - Pu[1:1+n, 0:m]) - np.float32(hdy) * (v - Pv[0:n, 1:1+m])).astype(np.float32)
        if t % 2 == 0: u = mu(eta, u, v); v = mv(eta, u, v)
        else: v = mv(eta, u, v); u = mu(eta, u, v)
        eta = co(eta, u, v)
        return {**F, "eta": eta, "u": u, "v": v}
    return StencilApp("swe", ["eta", "u", "v"], 1, body, ref, bc="zero", static=["alu", "alv", "mku", "mkv", "tmp"], params={"alpha": dt * f0})


def initial_fields(app, h, w, bx, by, seed=0):
    rng = np.random.default_rng(seed); n, m = h * bx, w * by
    if app.name == "grayscott":
        u = np.ones((n, m), np.float32); v = np.zeros((n, m), np.float32)
        u[n//2-2:n//2+2, m//2-2:m//2+2] = 0.5; v[n//2-2:n//2+2, m//2-2:m//2+2] = 0.25
        u += rng.uniform(-0.02, 0.02, (n, m)).astype(np.float32); v += rng.uniform(-0.02, 0.02, (n, m)).astype(np.float32)
        return {"u": u, "v": v, "rr": np.zeros((n, m), np.float32)}
    if app.name == "swe":
        yy, xx = np.mgrid[0:n, 0:m]; eta = np.exp(-((yy - n / 2) ** 2 + (xx - m / 2) ** 2) / (0.1 * n * m)).astype(np.float32)
        al = np.full((n, m), app.params["alpha"], np.float32); mku = np.ones((n, m), np.float32); mku[:, -1] = 0; mkv = np.ones((n, m), np.float32); mkv[-1, :] = 0
        return {"eta": eta, "u": np.zeros((n, m), np.float32), "v": np.zeros((n, m), np.float32), "alu": al, "alv": al, "mku": mku, "mkv": mkv, "tmp": np.zeros((n, m), np.float32)}
    return {f: rng.standard_normal((n, m)).astype(np.float32) for f in app.fields}


def dsr_probe(k):
    """DSR calibration apps (2026-12-01): one 2-D statement whose kernel holds exactly k mem4d objects (slots + base).
    dsr2: o = 0.5 (one slot + base); dsr3: o = 0.5 i (two slots + base); dsr4: ou = iu iv (three slots + base, the
    three-operand split turned off by the caller).  A halo exchange of radius 1 is kept so the carrier is the same."""
    if k == 2:
        def upd(src, dst): return lambda K, A: interior(K, lambda: K.assign(A[f"o{dst}"]("i", "j"), 0.5))
        body = [Phase(["x"], upd("x", "xB"), ["x"], ["xB"], 1), Phase(["xB"], upd("xB", "x"), ["xB"], ["x"], 1)]
        ref = lambda F, P, t: {"x": np.full_like(F["x"], 0.5)}
        return StencilApp("dsr2", ["x"], 1, body, ref, bc="periodic")
    if k == 3:
        def upd(src, dst): return lambda K, A: interior(K, lambda: K.assign(A[f"o{dst}"]("i", "j"), A[f"i{src}"]("i", "j") * 0.5))
        body = [Phase(["x"], upd("x", "xB"), ["x"], ["xB"], 1), Phase(["xB"], upd("xB", "x"), ["xB"], ["x"], 1)]
        ref = lambda F, P, t: {"x": (F["x"] * np.float32(0.5)).astype(np.float32)}
        return StencilApp("dsr3", ["x"], 1, body, ref, bc="periodic")
    def upd(u, v, un, vn):
        def f(K, A):
            interior(K, lambda: K.assign(A[f"o{un}"]("i", "j"), A[f"i{u}"]("i", "j") * A[f"i{v}"]("i", "j")))
            interior(K, lambda: K.assign(A[f"o{vn}"]("i", "j"), A[f"i{v}"]("i", "j") * 1.0))
        return f
    body = [Phase(["u", "v"], upd("u", "v", "uB", "vB"), ["u", "v"], ["uB", "vB"], 2), Phase(["uB", "vB"], upd("uB", "vB", "u", "v"), ["uB", "vB"], ["u", "v"], 2)]
    ref = lambda F, P, t: {"u": (F["u"] * F["v"]).astype(np.float32), "v": F["v"]}
    return StencilApp("dsr4", ["u", "v"], 1, body, ref, bc="periodic")


APPS = {"heateq9pt": heateq9pt, "grayscott": gray_scott, "swe": swe, "dsr2": lambda: dsr_probe(2), "dsr3": lambda: dsr_probe(3), "dsr4": lambda: dsr_probe(4)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--app", default="heateq9pt"); ap.add_argument("--grid", default="4x6"); ap.add_argument("--tile", default="2x2")
    ap.add_argument("--T", type=int, default=30); ap.add_argument("--arch", default="hw"); ap.add_argument("--out", default=None)
    ap.add_argument("--dsr-budget", type=int, default=None, help="override tilegen.TILE_DSR_BUDGET (0 = keep every 2-D form)"); ap.add_argument("--kernel-form", dest="kernel_form", choices=["vector", "scalar", "auto"], default=None, help="tile kernel form (tilegen.KERNEL_FORM)"); ap.add_argument("--no-flat2d", action="store_true", help="keep the mem4d form of 2-D statements (tilegen.FLAT_2D off; the DSR probes need it)"); ap.add_argument("--no-split3", action="store_true", help="keep three-operand 2-D statements whole (DSR probes)")
    ap.add_argument("--place", default=PLACE, choices=["auto", "fold", "plain"], help="PE placement of the tile grid (fold: periodic axes folded)")
    ap.add_argument("--halo", default=HALO, choices=["views", "strips"]); ap.add_argument("--form", default="2d", choices=["2d", "1d"], help="1d: VECTORISE_2D off (A/B of the mem4d form)")
    a = ap.parse_args(); HALO = a.halo; PLACE = a.place
    import tilegen as _TG
    if a.dsr_budget is not None: _TG.TILE_DSR_BUDGET = a.dsr_budget
    if a.no_split3: _TG.SPLIT3 = False
    if a.no_flat2d: _TG.FLAT_2D = False
    if a.kernel_form: _TG.KERNEL_FORM = a.kernel_form
    if a.form == "1d":
        import tilegen; tilegen.VECTORISE_2D = False
    h, w = map(int, a.grid.split("x")); bx, by = map(int, a.tile.split("x"))
    app = APPS[a.app](); fields0 = initial_fields(app, h, w, bx, by)
    err, info, S = check_numpy(app, h, w, bx, by, a.T, fields0)
    per, _ = model_per_step(app, h, w, bx, by)
    ks = ", ".join(f"{k.split('_')[1]} {v}" for k, v in info["kernels"].items())
    print(f"{app.name} {h}x{w} tiles {bx}x{by} T={a.T} bc={app.bc} place={info['place']}: tile-kernel execution vs numpy reference rel err {err:.1e}; body {info['ops_per_body']} ops / {info['steps_per_body']} steps; calib2 per time step {per:.0f}; kernel cycles {{{ks}}}")
    if a.out:
        e2 = build_package(app, h, w, bx, by, a.T, fields0, "wse3-hw" if a.arch == "hw" else "wse3-sim-1.4", a.out)
        print(f"package {a.out}: executor vs expected {e2:.1e}")
