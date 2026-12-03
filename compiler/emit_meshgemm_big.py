import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""MeshGEMM at large P x P (e.g. 256^2): per-PE programs are uniform, only ring positions, colors and routes
differ, and those depend on x (row streams) or y (column streams) alone.  So: take the PE program / host /
build scripts from a small emission, and build layout.csl from per-x and per-y tables obtained by allocating
thin grids (4 x P for the row ring, P x 4 for the column ring) -- exact, and cheap (1024 PEs each)."""
import sys, os, json, re; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, schedule_v4 as S4
from ir_point import IRPoint; from expand import expand; from route import allocate; import emit_csl
F.POSITIONS_PER_COLOR = 1
DIRS = {"N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST", "RAMP": "RAMP"}

K0 = ("RAMP>E", "W>E", "W>RAMP", "-"); K1 = ("E>RAMP", "E>W", "RAMP>W", "-")
def rule_tables(P):
    """per-position (x) colors and routes of the interleaved 2-hop ring of length P, as allocated by
    fabric.Fabric (period 4 in the interior, fixed end cases); validated against the allocator for P=8..64"""
    send = [[0, 3, 1, 2][x % 4] for x in range(P)]
    recv = [3, 2] + [[0, 3, 1, 2][(x - 2) % 4] for x in range(2, P - 1)] + [1]
    routes = {
        0: [K0[x % 4] for x in range(P)],
        1: ["-", "-"] + [K0[(x - 2) % 4] for x in range(2, P - 1)] + ["W>RAMP"],
        2: ["-"] + [K1[(x - 1) % 4] for x in range(1, P)],
        3: ["E>RAMP", "RAMP>W", "-"] + [K1[(x - 3) % 4] for x in range(3, P - 1)] + ["-"],
    }
    return send, recv, routes

def route_tuple(s):
    if s == "-": return None
    a, b = s.split(">"); return ((a,), (b,))

def thin_tables(h, w, n_dummy=None):
    """row tables if w is the long side (h=4), column tables if h is the long side"""
    P = max(h, w)
    pt = IRPoint("circulation", h, w, {"m": 8 * h, "k": 8 * P, "n": 8 * w, "placement": "interleave"})
    ex = expand(pt); f, color_of, res = allocate(ex)
    table = {}
    for c in f.colors:
        for pe, (rx, tx) in c.positions[0].items(): table[(pe, c.cid)] = (tuple(sorted(rx)), tuple(sorted(tx)))
    def s0(y, x): return ex.programs[(y, x)].steps[0]
    if w > h:    # row streams by x
        send = [color_of[[st for st, d, w_, b in s0(0, x).sends if st.startswith("row")][0]] for x in range(w)]
        recv = [color_of[[st for st, w_, b in s0(0, x).recvs if st.startswith("row")][0]] for x in range(w)]
        cols = sorted(set(send) | set(recv))
        routes = {cid: [table.get(((0, x), cid)) for x in range(w)] for cid in cols}
    else:        # column streams by y
        send = [color_of[[st for st, d, w_, b in s0(y, 0).sends if st.startswith("col")][0]] for y in range(h)]
        recv = [color_of[[st for st, w_, b in s0(y, 0).recvs if st.startswith("col")][0]] for y in range(h)]
        cols = sorted(set(send) | set(recv))
        routes = {cid: [table.get(((y, 0), cid)) for y in range(h)] for cid in cols}
    return send, recv, routes

def emit_big(P, n, dtype, arch, outdir, steps=None):
    bm = bk = bn = n // P
    # 1. small emission for pe.csl / run.py / build.sh templates
    small = IRPoint("circulation", 8, 8, {"m": n, "k": n, "n": n, "placement": "interleave"}, dtype=dtype)
    # the small point must have the same tile dims as the big one: use m=k=n=8*bm
    small = IRPoint("circulation", 8, 8, {"m": 8 * bm, "k": 8 * bk, "n": 8 * bn, "placement": "interleave"}, dtype=dtype)
    ex = expand(small); f, color_of, res = allocate(ex)
    emit_csl.emit(ex, f, color_of, outdir, arch=arch, dtype=dtype)
    # 2. tables from thin grids
    rs, rr, rr_ = rule_tables(P)
    rroutes = {cid: [route_tuple(x) for x in tab] for cid, tab in rr_.items()}
    cs0, cr0, cr_ = rule_tables(P)
    cs = [c + 4 for c in cs0]; cr = [c + 4 for c in cr0]
    NS = {"E": "S", "W": "N", "RAMP": "RAMP"}
    croutes = {cid + 4: [None if r is None else ((NS[r[0][0]],), (NS[r[1][0]],)) for r in [route_tuple(x) for x in tab]] for cid, tab in cr_.items()}
    ncolors = 8
    # 3. layout.csl
    kinds = {}
    def kind(r):
        if r is None: return 0
        kinds.setdefault(r, len(kinds) + 1); return kinds[r]
    L = [f"// generated ({arch}): circulation h={P} w={P} m={n} k={n} n={n} placement=interleave (loop layout)",
         f"const width: i16 = {P};", f"const height: i16 = {P};"]
    for cid in range(ncolors): L.append(f"const c{cid}: color = @get_color({cid});")
    L.append('const memcpy = @import_module("<memcpy/get_params>", .{ .width = width, .height = height });')
    L.append("layout {")
    L.append("  @set_rectangle(width, height);")
    L.append("  const colors = [" + str(ncolors) + "]color { " + ", ".join(f"c{i}" for i in range(ncolors)) + " };")
    L.append(f"  const send_row_tab = [width]u16 {{ {', '.join(map(str, rs))} }};")
    L.append(f"  const recv_row_tab = [width]u16 {{ {', '.join(map(str, rr))} }};")
    L.append(f"  const send_col_tab = [height]u16 {{ {', '.join(map(str, cs))} }};")
    L.append(f"  const recv_col_tab = [height]u16 {{ {', '.join(map(str, cr))} }};")
    for cid, tab in rroutes.items(): L.append(f"  const route_c{cid}_tab = [width]u16 {{ {', '.join(str(kind(r)) for r in tab)} }};")
    for cid, tab in croutes.items(): L.append(f"  const route_c{cid}_tab = [height]u16 {{ {', '.join(str(kind(r)) for r in tab)} }};")
    nsteps = P
    L.append("  comptime var pe_x: i16 = 0;")
    L.append("  while (pe_x < width) : (pe_x += 1) {")
    L.append("    comptime var pe_y: i16 = 0;")
    L.append("    while (pe_y < height) : (pe_y += 1) {")
    L.append(f'      @set_tile_code(pe_x, pe_y, "pe.csl", .{{ .memcpy_params = memcpy.get_params(pe_x), .bm = {bm}, .bk = {bk}, .bn = {bn}, .steps = {nsteps}, '
             f'.send_row_color = colors[send_row_tab[pe_x]], .send_col_color = colors[send_col_tab[pe_y]], '
             f'.recv_row_color = colors[recv_row_tab[pe_x]], .recv_col_color = colors[recv_col_tab[pe_y]] }});')
    for cid in rroutes:
        for r, kid in kinds.items():
            rxs = ", ".join(DIRS[d] for d in r[0]); txs = ", ".join(DIRS[d] for d in r[1])
            L.append(f"      if (route_c{cid}_tab[pe_x] == {kid}) {{ @set_color_config(pe_x, pe_y, c{cid}, .{{ .routes = .{{ .rx = .{{{rxs}}}, .tx = .{{{txs}}} }} }}); }}")
    for cid in croutes:
        for r, kid in kinds.items():
            rxs = ", ".join(DIRS[d] for d in r[0]); txs = ", ".join(DIRS[d] for d in r[1])
            L.append(f"      if (route_c{cid}_tab[pe_y] == {kid}) {{ @set_color_config(pe_x, pe_y, c{cid}, .{{ .routes = .{{ .rx = .{{{rxs}}}, .tx = .{{{txs}}} }} }}); }}")
    L.append("    }")
    L.append("  }")
    T = "f16" if dtype == "f16" else "f32"
    L += [f'  @export_name("A", [*]{T}, true);', f'  @export_name("B", [*]{T}, true);', f'  @export_name("C", [*]{T}, true);',
          '  @export_name("tsc", [*]u32, true);', '  @export_name("f_run", fn()void);', "}"]
    open(f"{outdir}/layout.csl", "w").write("\n".join(L) + "\n")
    # 4. run.py / build.sh constants for the big grid
    r = open(f"{outdir}/run.py").read()
    r = re.sub(r"m, k, n, h, w = \d+, \d+, \d+, \d+, \d+", f"m, k, n, h, w = {n}, {n}, {n}, {P}, {P}", r)
    open(f"{outdir}/run.py", "w").write(r)
    b = open(f"{outdir}/build.sh").read()
    b = re.sub(r"--fabric-dims=\d+,\d+", f"--fabric-dims={P + 7},{P + 2}", b)
    open(f"{outdir}/build.sh", "w").write(b)
    place = S4.interleave(P)
    json.dump({"place_row": place, "place_col": place}, open(f"{outdir}/skew.json", "w"))
    return ncolors, (bm, bk, bn), len(kinds)

if __name__ == "__main__":
    P, n = 256, 4096
    ROOT = "/mnt/user-data/outputs/gemm_3col"
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n)).astype(np.float32); B = rng.standard_normal((n, n)).astype(np.float32)
    for dtype in ("f16", "f32"):
        for arch, tree in (("wse3-sim-1.4", "sim"), ("wse3-hw", "hw")):
            out = f"{ROOT}/{tree}/col2_meshgemm_{P}x{P}_{n}_{dtype}"; os.makedirs(out, exist_ok=True)
            nc, tile, nk = emit_big(P, n, dtype, arch, out)
            np.save(f"{out}/A.npy", A); np.save(f"{out}/B.npy", B)
            hw = S4.HW(tile_gamma=True, step_overhead=700)
            rr = S4.analytic_circulation_cost(P, P, P, 1, 1, 1, 1, "interleave", "interleave", n, n, n, hw)
            json.dump({"predicted_cycles": rr["cost"], "note": "calibrated f32 model; f16 not calibrated"}, open(f"{out}/model.json", "w"))
            if arch == "wse3-hw": open(f"{out}/HW_DIALECT", "w").write("")
            print(f"{out}: colors={nc} tile={tile} route kinds={nk} model={rr['cost']:,.0f}")
