import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Unrolled log-depth binary-tree column reduce for GEMV (the lean carrier at large P): step s = 0..log2(P)-1,
PEs with bit s set and lower bits clear send their partial 2^s rows north to pe_y - 2^s; the PEs in between are
pure pass-throughs on that step's color.  One color per step (log2 P colors), static routes; a PE receives at
steps 0..t-1 (t = index of its lowest set bit, t = log2 P for the root) and sends once at step t.  Receives use
input queues 2..7 for steps 0..5 and rebind queues 2/3 for steps 6/7 (only PEs with t >= 7 need that: at 256^2
the root and pe_y = 128)."""
import os, sys, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np

def emit(P, M, N, dtype, arch, outdir):
    os.makedirs(outdir, exist_ok=True)
    L2 = P.bit_length() - 1; assert 1 << L2 == P
    Mt, Nt = M // P, N // P
    T = dtype; MOV = "@mov16" if dtype == "f16" else "@fmovs"; ADD = "@faddh" if dtype == "f16" else "@fadds"; FMAC = "@fmach" if dtype == "f16" else "@fmacs"
    simd = (".simd_mode = .{ .simd_max = true }, " if arch == "wse3-hw" else ".simd_mode = .{ .simd_64 = true }, ") if dtype == "f16" else ""
    fc = (lambda c: f".fabric_color = {c}, ") if arch != "wse3-hw" else (lambda c: "")
    # per PE: t = number of receive steps (lowest set bit of pe_y; root: L2); passed as comptime params
    recv_decl = "\n".join(f"param rc{s}: i16;                 // color id of step {s} (integer: also used for the runtime rebind)" for s in range(L2))
    qs = [2 + (s % 6) for s in range(L2)]
    fin_decl = "\n".join(f"const rcol{s}: color = @get_color(rc{s});\nvar fin{s} = @get_dsd(fabin_dsd, .{{ .extent = {Nt}, {simd}{fc(f'rcol{s}')}.input_queue = @get_input_queue({qs[s]}) }});" for s in range(L2))
    recv_code = "\n".join(
        f"    if (t > {s}) {{\n" +
        (f"        input_queue_config.encode_input_queue({qs[s]}, rc{s}, false);\n" if s >= 6 else "") +
        f"        {MOV}(r_dsd, fin{s}, .{{ .async = true, .ut_id = @get_ut_id(2), .activate = recv_done_id }});\n"
        f"        return;\n    }}" for s in range(L2))
    pe = f'''// generated ({arch}): GEMV y = x W, binary-tree column reduce, UNROLLED, {dtype}; P={P} log2={L2}
param memcpy_params;
param pe_y: i16;
param t: i16;                 // receive steps before this PE sends (root: {L2}, never sends)
param send_color: color;
{recv_decl}
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
const timestamp = @import_module("<time>");
const tile_config = @import_module("<tile_config>");
const input_queue_config = tile_config.input_queue_config;
const Mt: i16 = {Mt}; const Nt: i16 = {Nt};
var W = @zeros([{Mt * Nt}]{T}); var x = @zeros([{Mt}]{T}); var y = @zeros([{Nt}]{T}); var r = @zeros([{Nt}]{T});
var tsc = @zeros([3]u32); var tsc_start = @zeros([3]u16); var tsc_end = @zeros([3]u16);
var W_ptr: [*]{T} = &W; var x_ptr: [*]{T} = &x; var y_ptr: [*]{T} = &y; var tsc_ptr: [*]u32 = &tsc;
{fin_decl}
var fout = @get_dsd(fabout_dsd, .{{ .extent = {Nt}, {simd}{fc("send_color")}.output_queue = @get_output_queue(2) }});
var y_dsd = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{Nt}}} -> y[i] }});
var r_dsd = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{Nt}}} -> r[i] }});
var x_dsd = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{Mt}}} -> x[i] }});
var W_row0 = @get_dsd(mem1d_dsd, .{{ .tensor_access = |j|{{{Nt}}} -> W[j] }});
const dsr_dest1 = @get_dsr(dsr_dest, 1); const dsr_src0_1 = @get_dsr(dsr_src0, 1); const dsr_src1_1 = @get_dsr(dsr_src1, 1);
fn fmac_step(a: {T}) void {{ {FMAC}(dsr_dest1, dsr_src0_1, dsr_src1_1, a); }}
fn matvec() void {{
    @load_to_dsr(dsr_dest1, y_dsd, .{{ .save_address = false }});
    @load_to_dsr(dsr_src0_1, y_dsd, .{{ .save_address = false }});
    @load_to_dsr(dsr_src1_1, W_row0, .{{ .save_address = true }});
    @map(fmac_step, x_dsd);
}}
const recv_done_id: local_task_id = @get_local_task_id(9);
const send_done_id: local_task_id = @get_local_task_id(10);
var s: i16 = 0;         // next receive step

fn finish() void {{
    timestamp.get_timestamp(&tsc_end);
    var borrow: u32 = 0;
    var i: i16 = 0;
    while (i < 3) : (i += 1) {{
        const a: u32 = @as(u32, tsc_end[i]);
        const b: u32 = @as(u32, tsc_start[i]) + borrow;
        if (a >= b) {{ tsc[i] = a - b; borrow = 0; }} else {{ tsc[i] = a + 65536 - b; borrow = 1; }}
    }}
    sys_mod.unblock_cmd_stream();
}}

fn post_next() void {{
    // post the receive for step s (if this PE still has one), else send (or finish at the root)
    switch (s) {{
{chr(10).join(f"        {st} => {{ if (t > {st}) {{" + (f" input_queue_config.encode_input_queue(@as(u16, {qs[st]}), rc{st}, false);" if st >= 6 else "") + f" {MOV}(r_dsd, fin{st}, .{{ .async = true, .ut_id = @get_ut_id(2), .activate = recv_done_id }}); return; }} }}," for st in range(L2))}
        else => {{}},
    }}
    if (t == {L2}) {{ finish(); return; }}
    {MOV}(fout, y_dsd, .{{ .async = true, .ut_id = @get_ut_id(3), .activate = send_done_id }});
}}
task recv_done() void {{ {ADD}(y_dsd, y_dsd, r_dsd); s += 1; post_next(); }}
task send_done() void {{ finish(); }}

fn f_run() void {{
    timestamp.enable_tsc();
    timestamp.get_timestamp(&tsc_start);
    matvec();
    s = 0; post_next();
}}

comptime {{
    @bind_local_task(recv_done, recv_done_id);
    @bind_local_task(send_done, send_done_id);
{chr(10).join(f"    @initialize_queue(@get_input_queue({qs[st]}), .{{ .color = rcol{st} }});" for st in range(min(L2, 6)))}
    @initialize_queue(@get_output_queue(2), .{{ .color = send_color }});
    @export_symbol(W_ptr, "W"); @export_symbol(x_ptr, "x"); @export_symbol(y_ptr, "y"); @export_symbol(tsc_ptr, "tsc");
    @export_symbol(f_run);
}}
'''
    open(f"{outdir}/pe.csl", "w").write(pe)
    # layout: color s = step s; routes: sender pe_y (bit s set, lower bits clear): RAMP->N; receiver pe_y - 2^s: S->RAMP;
    # in-between PEs: S->N
    L = [f"// generated ({arch}): GEMV tree reduce, unrolled; P={P} M={M} N={N} {dtype}",
         f"const width: i16 = {P};", f"const height: i16 = {P};"]
    for s in range(L2): L.append(f"const c{s}: color = @get_color({s});")
    L.append("const cZ: color = @get_color(%d);" % L2)
    L.append('const memcpy = @import_module("<memcpy/get_params>", .{ .width = width, .height = height });')
    L += ["layout {", "  @set_rectangle(width, height);", "  comptime var pe_x: i16 = 0;", "  while (pe_x < width) : (pe_x += 1) {",
          "    comptime var pe_y: i16 = 0;", "    while (pe_y < height) : (pe_y += 1) {",
          "      comptime var t: i16 = 0;",
          f"      if (pe_y == 0) {{ t = {L2}; }} else {{ while ((pe_y >> t) & 1 == 0) : (t += 1) {{}} }}",
          "      " + "".join(f"const rc{s}: i16 = {s}; " for s in range(L2)),
          f"      const send_color: color = if (pe_y == 0) cZ else @get_color(t);",
          '      @set_tile_code(pe_x, pe_y, "pe.csl", .{ .memcpy_params = memcpy.get_params(pe_x), .pe_y = pe_y, .t = t, .send_color = send_color, '
          + ", ".join(f".rc{s} = rc{s}" for s in range(L2)) + " });"]
    for s in range(L2):
        L.append(f"      // step {s}: senders pe_y with lowest set bit {s}; path of 2^{s} hops north")
        L.append(f"      if (pe_y % {1 << (s + 1)} == {1 << s}) {{ @set_color_config(pe_x, pe_y, c{s}, .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{NORTH}} }} }}); }}")
        L.append(f"      else if (pe_y % {1 << (s + 1)} == 0 and pe_y + {1 << s} < height) {{ @set_color_config(pe_x, pe_y, c{s}, .{{ .routes = .{{ .rx = .{{SOUTH}}, .tx = .{{RAMP}} }} }}); }}")
        if s > 0:
            L.append(f"      else if (pe_y % {1 << (s + 1)} > 0 and pe_y % {1 << (s + 1)} < {1 << s}) {{ @set_color_config(pe_x, pe_y, c{s}, .{{ .routes = .{{ .rx = .{{SOUTH}}, .tx = .{{NORTH}} }} }}); }}")
    L += ["    }", "  }", f'  @export_name("W", [*]{T}, true); @export_name("x", [*]{T}, true); @export_name("y", [*]{T}, true);',
          '  @export_name("tsc", [*]u32, true); @export_name("f_run", fn()void);', "}"]
    open(f"{outdir}/layout.csl", "w").write("\n".join(L) + "\n")
    # host: same as the chain's, root row 0
    import emit_gemv_unrolled as EU
    EU.emit(P, M, N, dtype, arch, outdir + "_tmp")
    run = open(outdir + "_tmp/run.py").read().replace(f"root = {P // 2}", "root = 0").replace(f", {P // 2}\n", ", 0\n")
    run = run.replace(f"P, M, N, Mt, Nt, root = {P}, {M}, {N}, {Mt}, {Nt}, {P // 2}", f"P, M, N, Mt, Nt, root = {P}, {M}, {N}, {Mt}, {Nt}, 0")
    open(f"{outdir}/run.py", "w").write(run)
    open(f"{outdir}/build.sh", "w").write(open(outdir + "_tmp/build.sh").read())
    import shutil; shutil.rmtree(outdir + "_tmp")
    if arch == "wse3-hw": open(f"{outdir}/HW_DIALECT", "w").write("")

if __name__ == "__main__":
    ROOT = "/mnt/user-data/outputs/gemv_3col"
    for (P, n) in ((8, 64), (8, 128), (8, 512), (256, 4096)):
        for dtype in ("f16", "f32"):
            for arch, tree in (("wse3-sim-1.4", "sim"), ("wse3-hw", "hw")):
                emit(P, n, n, dtype, arch, f"{ROOT}/{tree}/col3_gemv_tree_unrolled_{P}x{P}_{n}_{dtype}")
    print("tree-unrolled GEMV written")
