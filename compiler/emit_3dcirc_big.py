import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Column 3 at wafer scale: 3D with IN-LAYER CIRCULATION (c = c_r x c_c interleaved layers; each layer runs the
MeshGEMM ring over its own k-slab; then a reduce-scatter of C across the layers), for grids where local layers do
not fit the PE memory (256^2 / 4096^3: the search's feasible pick is c = 2x4; this emitter does c = 2x2, the
square-layer case the expanded ring emitter supports, predicted 2,086,911 vs 1,995,861 for 2x4 and 2,391,001 for 2D).

Construction: the single-layer MeshGEMM pe.csl (emit_csl) is extended with two reduce phases after the ring steps
(row partner x^1 exchanges C halves, column partner y^1 exchanges quarters); the layout applies the validated
per-position ring rule (emit_meshgemm_big.rule_tables) in LAYER coordinates with physical stride 2, each layer
getting its own 4+4 colors (the other layers' PEs are pure pass-throughs), plus 4 reduce colors: 20 colors."""
import sys, os, json, re; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, schedule_v4 as S4
from ir_point import IRPoint; from expand import expand; from route import allocate; import emit_csl
from emit_meshgemm_big import rule_tables, route_tuple
F.POSITIONS_PER_COLOR = 1
DIRS = {"N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST", "RAMP": "RAMP"}

def physical_tables(P, stride, nlayers_axis):
    """per physical position (length P): send/recv color and per-color route, for `nlayers_axis` interleaved
    layers of ring length P/stride each; colors of layer l are offset by 4*l"""
    Pl = P // stride
    send_l, recv_l, routes_l = rule_tables(Pl)
    send = [0] * P; recv = [0] * P; routes = {}
    for l in range(nlayers_axis):
        for xl in range(Pl):
            x = xl * stride + l
            send[x] = send_l[xl] + 4 * l; recv[x] = recv_l[xl] + 4 * l
        for cid, tab in routes_l.items():
            col = cid + 4 * l; phys = [None] * P
            # expand each layer-position route into physical positions: a layer stream from xl to xl+d (d in {1,2})
            # covers physical x0 = xl*stride+l .. x1 = (xl+d)*stride+l; intermediates pass through
            for xl in range(Pl):
                r = route_tuple(tab[xl])
                if r is None: continue
                x = xl * stride + l
                rx, tx = r[0][0], r[1][0]
                if rx == "RAMP":                     # a source: the stream runs in direction tx for d layer hops
                    sgn = 1 if tx in ("E", "S") else -1
                    # find its sink: the next layer position with a (opp)>RAMP route on this color in that direction
                    d = 1
                    while 0 <= xl + sgn * d < Pl:
                        rr = route_tuple(tab[xl + sgn * d])
                        if rr is not None and rr[1][0] == "RAMP": break
                        d += 1
                    x1 = (xl + sgn * d) * stride + l
                    phys[x] = ((("RAMP",), (tx,)))
                    opp = {"E": "W", "W": "E", "S": "N", "N": "S"}[tx]
                    for p in range(min(x, x1) + 1, max(x, x1)):
                        phys[p] = (((opp,), (tx,)))
                    phys[x1] = (((opp,), ("RAMP",)))
            routes[col] = phys
    return send, recv, routes

def emit_3dcirc(P, n, c_r, c_c, dtype, arch, outdir):
    assert c_r == 2 and c_c == 2, "square layers of stride 2 (c = 2x2) in this version"
    c = c_r * c_c; Pl = P // 2
    bm = n // Pl; bn = n // Pl; bk = (n // c) // Pl          # per-layer ring: tile bm x bk per step, k-slab n/c
    # 1. base pe.csl from the single-layer emitter (tile bm x bk x bn, ring length Pl)
    small = IRPoint("circulation", 8, 8, {"m": 8 * bm, "k": 8 * bk, "n": 8 * bn, "placement": "interleave"}, dtype=dtype)
    ex = expand(small); f, color_of, res = allocate(ex)
    emit_csl.emit(ex, f, color_of, outdir, arch=arch, dtype=dtype)
    pe = open(f"{outdir}/pe.csl").read()
    T = dtype; MOV = "@mov16" if dtype == "f16" else "@fmovs"; ADD = "@faddh" if dtype == "f16" else "@fadds"
    simd = (".simd_mode = .{ .simd_max = true }, " if arch == "wse3-hw" else ".simd_mode = .{ .simd_64 = true }, ") if dtype == "f16" else ""
    fc = (lambda c_: f".fabric_color = {c_}, ") if arch != "wse3-hw" else (lambda c_: "")
    half = bm * bn // 2; quarter = bm * bn // 4
    # 2. reduce-scatter phases appended to the state machine
    pe = pe.replace("param recv_row_color: color; param recv_col_color: color;",
        "param recv_row_color: color; param recv_col_color: color;\n"
        "param rs_row_send: color; param rs_row_recv: color; param rs_col_send: color; param rs_col_recv: color;\n"
        "param keep_top: bool; param keep_first: bool;")
    pe = pe.replace("var tmp = @zeros([bm * bn]{T});".replace("{T}", T),
        f"var tmp = @zeros([bm * bn]{T});\n"
        f"// cross-layer reduce-scatter: row partner (x^1) exchanges C halves, column partner (y^1) quarters\n"
        f"const iqR = @get_input_queue(6); const oqR = @get_output_queue(6);\n"
        f"const iqS = @get_input_queue(7); const oqS = @get_output_queue(7);\n"
        f"var outR = @get_dsd(fabout_dsd, .{{ .extent = {half}, {simd}{fc('rs_row_send')}.output_queue = oqR }});\n"
        f"var inR  = @get_dsd(fabin_dsd,  .{{ .extent = {half}, {simd}{fc('rs_row_recv')}.input_queue = iqR }});\n"
        f"var outS = @get_dsd(fabout_dsd, .{{ .extent = {quarter}, {simd}{fc('rs_col_send')}.output_queue = oqS }});\n"
        f"var inS  = @get_dsd(fabin_dsd,  .{{ .extent = {quarter}, {simd}{fc('rs_col_recv')}.input_queue = iqS }});\n"
        f"var C_top = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{half}}} -> C[i] }});\n"
        f"var C_bot = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{half}}} -> C[{half} + i] }});\n"
        f"var tmp_half = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{half}}} -> tmp[i] }});\n"
        f"var tmp_q = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{quarter}}} -> tmp[i] }});\n"
        f"var kept_off: i16 = 0;\n")
    # step_task: after the ring steps, two more steps
    pe = pe.replace("task step_task() void {\n    if (step == steps) { finish(); return; }",
        f"task step_task() void {{\n"
        f"    if (step == steps) {{\n"
        f"        // R1: exchange halves with the row partner; keep_top keeps rows [0, bm/2)\n"
        f"        comm_posted = true;\n"
        f"        if (keep_top) {{ {MOV}(outR, C_bot, .{{ .async = true, .ut_id = utOutA, .activate = sendA_done_id }}); }}\n"
        f"        else {{ {MOV}(outR, C_top, .{{ .async = true, .ut_id = utOutA, .activate = sendA_done_id }}); }}\n"
        f"        {MOV}(tmp_half, inR, .{{ .async = true, .ut_id = utInA, .activate = recvA_done_id }});\n"
        f"        f_sendB = true; f_recvB = true; f_compute = true; @activate(check_id); return;\n"
        f"    }}\n"
        f"    if (step == steps + 1) {{\n"
        f"        if (keep_top) {{ {ADD}(C_top, C_top, tmp_half); kept_off = 0; }} else {{ {ADD}(C_bot, C_bot, tmp_half); kept_off = {half}; }}\n"
        f"        // R2: exchange quarters of the kept half with the column partner; keep_first keeps its first quarter\n"
        f"        comm_posted = true;\n"
        f"        const q0 = @increment_dsd_offset(tmp_q, 0, {T});\n"
        f"        if (keep_first) {{\n"
        f"            {MOV}(outS, @set_dsd_length(@increment_dsd_offset(C_top, kept_off + {quarter}, {T}), {quarter}), .{{ .async = true, .ut_id = utOutA, .activate = sendA_done_id }});\n"
        f"        }} else {{\n"
        f"            {MOV}(outS, @set_dsd_length(@increment_dsd_offset(C_top, kept_off, {T}), {quarter}), .{{ .async = true, .ut_id = utOutA, .activate = sendA_done_id }});\n"
        f"        }}\n"
        f"        {MOV}(q0, inS, .{{ .async = true, .ut_id = utInA, .activate = recvA_done_id }});\n"
        f"        f_sendB = true; f_recvB = true; f_compute = true; @activate(check_id); return;\n"
        f"    }}\n"
        f"    if (step == steps + 2) {{\n"
        f"        if (keep_first) {{ var dst = @set_dsd_length(@increment_dsd_offset(C_top, kept_off, {T}), {quarter}); {ADD}(dst, dst, tmp_q); }}\n"
        f"        else {{ var dst = @set_dsd_length(@increment_dsd_offset(C_top, kept_off + {quarter}, {T}), {quarter}); {ADD}(dst, dst, tmp_q); }}\n"
        f"        finish(); return;\n"
        f"    }}")
    pe = pe.replace("    @initialize_queue(oqB, .{ .color = send_col_color });",
        "    @initialize_queue(oqB, .{ .color = send_col_color });\n"
        "    @initialize_queue(iqR, .{ .color = rs_row_recv });\n    @initialize_queue(oqR, .{ .color = rs_row_send });\n"
        "    @initialize_queue(iqS, .{ .color = rs_col_recv });\n    @initialize_queue(oqS, .{ .color = rs_col_send });")
    assert "rs_row_send" in pe and "steps + 2" in pe
    open(f"{outdir}/pe.csl", "w").write(pe)
    # 3. layout: layer ring colors 0..15 (row: lc*4.., col: 8 + lr*4..), reduce colors 16..19
    rs, rr, rroutes = physical_tables(P, 2, 2)
    cs0, cr0, croutes0 = physical_tables(P, 2, 2)
    cs = [v + 8 for v in cs0]; cr = [v + 8 for v in cr0]
    NS = {"E": "S", "W": "N", "RAMP": "RAMP"}
    croutes = {cid + 8: [None if r is None else ((NS[r[0][0]],), (NS[r[1][0]],)) for r in tab] for cid, tab in croutes0.items()}
    RE, RW, RSo, RN = 16, 17, 18, 19     # reduce colors: east-going, west-going, south-going, north-going
    kinds = {}
    def kind(r):
        if r is None: return 0
        kinds.setdefault(r, len(kinds) + 1); return kinds[r]
    ncolors = 20
    L = [f"// generated ({arch}): 3D in-layer circulation, c=2x2 interleaved layers, P={P} n={n} ({dtype})",
         f"const width: i16 = {P};", f"const height: i16 = {P};"]
    for cid in range(ncolors): L.append(f"const c{cid}: color = @get_color({cid});")
    L.append('const memcpy = @import_module("<memcpy/get_params>", .{ .width = width, .height = height });')
    L.append("layout {"); L.append("  @set_rectangle(width, height);")
    L.append("  const colors = [" + str(ncolors) + "]color { " + ", ".join(f"c{i}" for i in range(ncolors)) + " };")
    L.append(f"  const send_row_tab = [width]u16 {{ {', '.join(map(str, rs))} }};")
    L.append(f"  const recv_row_tab = [width]u16 {{ {', '.join(map(str, rr))} }};")
    L.append(f"  const send_col_tab = [height]u16 {{ {', '.join(map(str, cs))} }};")
    L.append(f"  const recv_col_tab = [height]u16 {{ {', '.join(map(str, cr))} }};")
    for cid, tab in rroutes.items(): L.append(f"  const route_c{cid}_tab = [width]u16 {{ {', '.join(str(kind(r)) for r in tab)} }};")
    for cid, tab in croutes.items(): L.append(f"  const route_c{cid}_tab = [height]u16 {{ {', '.join(str(kind(r)) for r in tab)} }};")
    L.append("  comptime var pe_x: i16 = 0;")
    L.append("  while (pe_x < width) : (pe_x += 1) {")
    L.append("    comptime var pe_y: i16 = 0;")
    L.append("    while (pe_y < height) : (pe_y += 1) {")
    L.append("      const even_x: bool = (pe_x % 2 == 0); const even_y: bool = (pe_y % 2 == 0);")
    L.append(f'      @set_tile_code(pe_x, pe_y, "pe.csl", .{{ .memcpy_params = memcpy.get_params(pe_x), .bm = {bm}, .bk = {bk}, .bn = {bn}, .steps = {Pl}, '
             f'.send_row_color = colors[send_row_tab[pe_x]], .send_col_color = colors[send_col_tab[pe_y]], '
             f'.recv_row_color = colors[recv_row_tab[pe_x]], .recv_col_color = colors[recv_col_tab[pe_y]], '
             f'.rs_row_send = if (even_x) c{RE} else c{RW}, .rs_row_recv = if (even_x) c{RW} else c{RE}, '
             f'.rs_col_send = if (even_y) c{RSo} else c{RN}, .rs_col_recv = if (even_y) c{RN} else c{RSo}, '
             f'.keep_top = even_x, .keep_first = even_y }});')
    for cid in rroutes:
        for r, kid in kinds.items():
            rxs = ", ".join(DIRS[d] for d in r[0]); txs = ", ".join(DIRS[d] for d in r[1])
            L.append(f"      if (route_c{cid}_tab[pe_x] == {kid}) {{ @set_color_config(pe_x, pe_y, c{cid}, .{{ .routes = .{{ .rx = .{{{rxs}}}, .tx = .{{{txs}}} }} }}); }}")
    for cid in croutes:
        for r, kid in kinds.items():
            rxs = ", ".join(DIRS[d] for d in r[0]); txs = ", ".join(DIRS[d] for d in r[1])
            L.append(f"      if (route_c{cid}_tab[pe_y] == {kid}) {{ @set_color_config(pe_x, pe_y, c{cid}, .{{ .routes = .{{ .rx = .{{{rxs}}}, .tx = .{{{txs}}} }} }}); }}")
    # reduce routes: even x sends east on c16 (odd x receives), odd x sends west on c17 (even receives); same for y
    L.append(f"      if (even_x) {{ @set_color_config(pe_x, pe_y, c{RE}, .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{EAST}} }} }}); @set_color_config(pe_x, pe_y, c{RW}, .{{ .routes = .{{ .rx = .{{EAST}}, .tx = .{{RAMP}} }} }}); }}")
    L.append(f"      else {{ @set_color_config(pe_x, pe_y, c{RE}, .{{ .routes = .{{ .rx = .{{WEST}}, .tx = .{{RAMP}} }} }}); @set_color_config(pe_x, pe_y, c{RW}, .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{WEST}} }} }}); }}")
    L.append(f"      if (even_y) {{ @set_color_config(pe_x, pe_y, c{RSo}, .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{SOUTH}} }} }}); @set_color_config(pe_x, pe_y, c{RN}, .{{ .routes = .{{ .rx = .{{SOUTH}}, .tx = .{{RAMP}} }} }}); }}")
    L.append(f"      else {{ @set_color_config(pe_x, pe_y, c{RSo}, .{{ .routes = .{{ .rx = .{{NORTH}}, .tx = .{{RAMP}} }} }}); @set_color_config(pe_x, pe_y, c{RN}, .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{NORTH}} }} }}); }}")
    L.append("    }"); L.append("  }")
    L += [f'  @export_name("A", [*]{T}, true);', f'  @export_name("B", [*]{T}, true);', f'  @export_name("C", [*]{T}, true);',
          '  @export_name("tsc", [*]u32, true);', '  @export_name("f_run", fn()void);', "}"]
    open(f"{outdir}/layout.csl", "w").write("\n".join(L) + "\n")
    # 4. host: per-layer skew and k-slab; final C assembled from the kept quarters
    place = S4.interleave(Pl); pos = {p: i for i, p in enumerate(place)}
    json.dump({"place_row": place, "place_col": place, "layers": [c_r, c_c], "bm": bm, "bk": bk, "bn": bn, "half": half, "quarter": quarter}, open(f"{outdir}/skew.json", "w"))
    R = f'''"""host: 3D in-layer circulation (c=2x2 interleaved).  PE (y,x): layer l = (y%2)*2 + x%2 handles k-slab l; layer
coordinates (yl, xl) = (y//2, x//2); ring positions pos[yl], pos[xl]; Cannon skew inside the slab.  It ends holding
rows [lc*bm/2 + lr*bm/4, +bm/4) of C tile (pos_c[yl], pos_r[xl])."""
import json, argparse, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="out"); ap.add_argument("--cmaddr", default=None)
args = ap.parse_args()
P, n, Pl = {P}, {n}, {Pl}; bm, bk, bn = {bm}, {bk}, {bn}
sk = json.load(open("skew.json")); place = sk["place_row"]; pos = {{p: i for i, p in enumerate(place)}}
A_full = np.load("A.npy"); B_full = np.load("B.npy")
DT = np.{"float16" if dtype == "f16" else "float32"}; MT = MemcpyDataType.{"MEMCPY_16BIT" if dtype == "f16" else "MEMCPY_32BIT"}
def to_host(a): return a.ravel().view(np.uint16).astype(np.uint32) if DT == np.float16 else a.ravel()
runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
A_sym = runner.get_id("A"); B_sym = runner.get_id("B"); C_sym = runner.get_id("C"); T_sym = runner.get_id("tsc")
runner.load(); runner.run()
A_buf = np.zeros((P, P, bm * bk), DT); B_buf = np.zeros((P, P, bk * bn), DT)
kslab = n // 4
for y in range(P):
    for x in range(P):
        l = (y % 2) * 2 + (x % 2); yl, xl = y // 2, x // 2
        i, j = pos[yl], pos[xl]; s = (i + j) % Pl
        k0 = l * kslab
        A_buf[y, x] = A_full[i*bm:(i+1)*bm, k0 + s*bk:k0 + (s+1)*bk].astype(DT).ravel()
        B_buf[y, x] = B_full[k0 + s*bk:k0 + (s+1)*bk, j*bn:(j+1)*bn].astype(DT).ravel()
runner.memcpy_h2d(A_sym, to_host(A_buf), 0, 0, P, P, bm * bk, streaming=False, data_type=MT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.memcpy_h2d(B_sym, to_host(B_buf), 0, 0, P, P, bk * bn, streaming=False, data_type=MT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.launch("f_run", nonblock=False)
C_raw = np.zeros(P * P * bm * bn, np.uint32 if DT == np.float16 else np.float32)
runner.memcpy_d2h(C_raw, C_sym, 0, 0, P, P, bm * bn, streaming=False, data_type=MT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
C_buf = (C_raw.astype(np.uint16).view(np.float16) if DT == np.float16 else C_raw).reshape(P, P, bm, bn)
T_buf = np.zeros(P * P * 3, np.uint32)
runner.memcpy_d2h(T_buf, T_sym, 0, 0, P, P, 3, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.stop()
C = np.zeros((n, n), np.float32); q = bm // 4
for y in range(P):
    for x in range(P):
        lr, lc = y % 2, x % 2; yl, xl = y // 2, x // 2; i, j = pos[yl], pos[xl]
        r0 = lc * (bm // 2) + lr * q
        C[i*bm + r0:i*bm + r0 + q, j*bn:(j+1)*bn] = C_buf[y, x, r0:r0 + q, :].astype(np.float32)
ref = A_full.astype(np.float32) @ B_full.astype(np.float32)
mask = np.abs(ref) > 1
rel = (np.abs(C - ref)[mask] / np.abs(ref)[mask]).max()
eps = 2.0 ** -11 if DT == np.float16 else 2.0 ** -24
tol = 10 * np.sqrt(n) * eps
print("max rel error (|ref|>1):", rel, " tolerance 10*sqrt(k)*eps =", tol, "PASS" if rel <= tol else "FAIL", "(layered accumulation: expect ~1/sqrt(c) of this)")
T = T_buf.reshape(P, P, 3)
cycles = T[:, :, 0].astype(np.uint64) | (T[:, :, 1].astype(np.uint64) << 16) | (T[:, :, 2].astype(np.uint64) << 32)
print("cycles (per-PE end-start): max", int(cycles.max()), "min", int(cycles.min()), " model:", json.load(open("model.json")).get("predicted_cycles"))
'''
    open(f"{outdir}/run.py", "w").write(R)
    open(f"{outdir}/build.sh", "w").write(f"#!/bin/bash\nset -e\ncslc ./layout.csl --arch wse3 --fabric-dims={P + 7},{P + 2} --fabric-offsets=4,1 --memcpy --channels=1 -o out\ncs_python run.py --name out\n")
    return bm, bk, bn, len(kinds)

if __name__ == "__main__":
    ROOT = "/mnt/user-data/outputs/gemm_3col"
    for (P, n) in ((256, 4096), (8, 128)):
        rng = np.random.default_rng(0); A = rng.standard_normal((n, n)).astype(np.float32); B = rng.standard_normal((n, n)).astype(np.float32)
        for dtype in ("f32", "f16"):
            for arch, tree in (("wse3-sim-1.4", "sim"), ("wse3-hw", "hw")):
                out = f"{ROOT}/{tree}/col3_3dcirc_c4_{P}x{P}_{n}_{dtype}"; os.makedirs(out, exist_ok=True)
                bm, bk, bn, nk = emit_3dcirc(P, n, 2, 2, dtype, arch, out)
                np.save(f"{out}/A.npy", A); np.save(f"{out}/B.npy", B)
                hw = S4.HW(tile_gamma=True, step_overhead=700)
                r = S4.analytic_3d_cost(P, P, 2, 2, "circ", n, n, n, hw, layout="interleaved")
                json.dump({"predicted_cycles": r["cost"], "note": "3D c=2x2 in-layer circulation (model without input distribution term)"}, open(f"{out}/model.json", "w"))
                if arch == "wse3-hw": open(f"{out}/HW_DIALECT", "w").write("")
                print(f"{out}: tile {bm}x{bk}x{bn} steps={P//2} route kinds={nk} model={r['cost']:,.0f}")
