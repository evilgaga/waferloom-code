import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Lean carrier for latency-bound kernels: the GEMV single bidirectional-chain reduce, UNROLLED at compile time
(no interpreter, no instruction table, no per-instruction dispatch).  Per PE the whole program is:
   local matvec (localgen DSR/@map form)  ->  [receive upstream partial, add]  ->  [send downstream]
Roles by pe_y (comptime): above the root: receive from north (if not the top), send south; below: receive from
south (if not the bottom), send north; root: receive from both, add both.  Two colors (push-south, push-north),
static 1-hop routes, one input queue + one output queue per PE.  The same structure WaferLLM's MeshGEMV uses."""
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, localgen

def emit(P, M, N, dtype, arch, outdir):
    os.makedirs(outdir, exist_ok=True)
    Mt, Nt = M // P, N // P; root = P // 2
    T = dtype; MOV = "@mov16" if dtype == "f16" else "@fmovs"; ADD = "@faddh" if dtype == "f16" else "@fadds"
    FMAC = "@fmach" if dtype == "f16" else "@fmacs"
    simd = (".simd_mode = .{ .simd_max = true }, " if arch == "wse3-hw" else ".simd_mode = .{ .simd_64 = true }, ") if dtype == "f16" else ""
    fc = (lambda c: f".fabric_color = {c}, ") if arch != "wse3-hw" else (lambda c: "")
    kw = "var"
    pe = f'''// generated ({arch}): GEMV y = x W, single bidirectional column chain, UNROLLED (lean carrier), {dtype}
param memcpy_params;
param pe_y: i16;
param recv_color: color; param send_color: color;        // the chain colors this PE uses (push-south / push-north)
param is_root: bool; param has_up: bool; param has_down: bool;   // root receives from both sides
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
const timestamp = @import_module("<time>");
const Mt: i16 = {Mt}; const Nt: i16 = {Nt};
var W = @zeros([{Mt * Nt}]{T});     // W tile, row-major Mt x Nt
var x = @zeros([{Mt}]{T});
var y = @zeros([{Nt}]{T});
var r1 = @zeros([{Nt}]{T});         // partial from the north side
var r2 = @zeros([{Nt}]{T});         // partial from the south side (root only)
var tsc = @zeros([3]u32); var tsc_start = @zeros([3]u16); var tsc_end = @zeros([3]u16);
var W_ptr: [*]{T} = &W; var x_ptr: [*]{T} = &x; var y_ptr: [*]{T} = &y; var tsc_ptr: [*]u32 = &tsc;

const iqA = @get_input_queue(2); const oqA = @get_output_queue(2);
const iqB = @get_input_queue(3);                             // root's second side
const utIn: ut_id = @get_ut_id(2); const utIn2: ut_id = @get_ut_id(3); const utOut: ut_id = @get_ut_id(4);
param recv2_color: color;                                     // root: the other side's color
{kw} inA  = @get_dsd(fabin_dsd,  .{{ .extent = {Nt}, {simd}{fc("recv_color")}.input_queue = iqA }});
{kw} inB  = @get_dsd(fabin_dsd,  .{{ .extent = {Nt}, {simd}{fc("recv2_color")}.input_queue = iqB }});
{kw} outA = @get_dsd(fabout_dsd, .{{ .extent = {Nt}, {simd}{fc("send_color")}.output_queue = oqA }});
{kw} y_dsd = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{Nt}}} -> y[i] }});
{kw} r1_dsd = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{Nt}}} -> r1[i] }});
{kw} r2_dsd = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{Nt}}} -> r2[i] }});
{kw} x_dsd = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{Mt}}} -> x[i] }});
{kw} W_row0 = @get_dsd(mem1d_dsd, .{{ .tensor_access = |j|{{{Nt}}} -> W[j] }});
const dsr_dest1 = @get_dsr(dsr_dest, 1); const dsr_src0_1 = @get_dsr(dsr_src0, 1); const dsr_src1_1 = @get_dsr(dsr_src1, 1);

fn fmac_step(a: {T}) void {{ {FMAC}(dsr_dest1, dsr_src0_1, dsr_src1_1, a); }}
fn matvec() void {{
    // y[Nt] = x[Mt] . W: @map over x, src1 walks W row by row (WaferLLM's MeshGEMV form)
    @load_to_dsr(dsr_dest1, y_dsd, .{{ .save_address = false }});
    @load_to_dsr(dsr_src0_1, y_dsd, .{{ .save_address = false }});
    @load_to_dsr(dsr_src1_1, W_row0, .{{ .save_address = true }});
    @map(fmac_step, x_dsd);
}}

const recv1_done_id: local_task_id = @get_local_task_id(9);
const recv2_done_id: local_task_id = @get_local_task_id(10);
const send_done_id: local_task_id = @get_local_task_id(11);
var pending: i16 = 0;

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

fn forward() void {{
    // all inputs are in: add them, then either send downstream or (root) finish
    if (has_up or has_down) {{ {ADD}(y_dsd, y_dsd, r1_dsd); }}
    if (is_root) {{
        if (has_up and has_down) {{ {ADD}(y_dsd, y_dsd, r2_dsd); }}
        finish(); return;
    }}
    {MOV}(outA, y_dsd, .{{ .async = true, .ut_id = utOut, .activate = send_done_id }});
}}

task recv1_done() void {{ pending -= 1; if (pending == 0) {{ forward(); }} }}
task recv2_done() void {{ pending -= 1; if (pending == 0) {{ forward(); }} }}
task send_done() void {{ finish(); }}

fn f_run() void {{
    timestamp.enable_tsc();
    timestamp.get_timestamp(&tsc_start);
    // post the receives first (in-band: upstream partials may already be on their way), then compute
    pending = 0;
    if (is_root) {{
        if (has_up) {{ pending += 1; {MOV}(r1_dsd, inA, .{{ .async = true, .ut_id = utIn, .activate = recv1_done_id }}); }}
        if (has_down) {{ pending += 1; {MOV}(r2_dsd, inB, .{{ .async = true, .ut_id = utIn2, .activate = recv2_done_id }}); }}
    }} else if (has_up or has_down) {{
        pending += 1; {MOV}(r1_dsd, inA, .{{ .async = true, .ut_id = utIn, .activate = recv1_done_id }});
    }}
    matvec();
    if (pending == 0) {{ forward(); }}
}}

comptime {{
    @bind_local_task(recv1_done, recv1_done_id);
    @bind_local_task(recv2_done, recv2_done_id);
    @bind_local_task(send_done, send_done_id);
    @initialize_queue(iqA, .{{ .color = recv_color }});
    @initialize_queue(iqB, .{{ .color = recv2_color }});
    @initialize_queue(oqA, .{{ .color = send_color }});
    @export_symbol(W_ptr, "W"); @export_symbol(x_ptr, "x"); @export_symbol(y_ptr, "y"); @export_symbol(tsc_ptr, "tsc");
    @export_symbol(f_run);
}}
'''
    open(f"{outdir}/pe.csl", "w").write(pe)
    # layout: color 0 = push-south (used by PEs above the root), color 1 = push-north (below).  Routes 1-hop.
    L = [f"// generated ({arch}): GEMV chain reduce, unrolled; P={P} M={M} N={N} {dtype}",
         f"const width: i16 = {P};", f"const height: i16 = {P};",
         "// two-color parity-alternating chains: hop y->y+1 rides cS[y%2]; a PE's receive and send never share a color",
         "// (wse3: one rx direction per route; a single-color store-and-forward chain is illegal -- found on CS-3)",
         "const cS0: color = @get_color(0); const cS1: color = @get_color(1); const cN0: color = @get_color(2); const cN1: color = @get_color(3); const cZ: color = @get_color(4);",
         'const memcpy = @import_module("<memcpy/get_params>", .{ .width = width, .height = height });',
         "layout {", "  @set_rectangle(width, height);",
         "  comptime var pe_x: i16 = 0;", "  while (pe_x < width) : (pe_x += 1) {",
         "    comptime var pe_y: i16 = 0;", "    while (pe_y < height) : (pe_y += 1) {",
         f"      const root: i16 = {root};",
         "      const above: bool = pe_y < root; const below: bool = pe_y > root; const is_root: bool = pe_y == root;",
         "      const has_up: bool = (above and pe_y > 0) or (is_root and root > 0);",
         "      const has_down: bool = (below and pe_y < height - 1) or (is_root and root < height - 1);",

         "      // south-going hop y -> y+1 uses cS[y%2]; north-going hop y -> y-1 uses cN[y%2]",
         "      const sendS: color = if (pe_y % 2 == 0) cS0 else cS1; const recvS: color = if ((pe_y + 1) % 2 == 0) cS0 else cS1;",
         "      const sendN: color = if (pe_y % 2 == 0) cN0 else cN1; const recvN: color = if ((pe_y + 1) % 2 == 0) cN0 else cN1;",
         "      @set_tile_code(pe_x, pe_y, \"pe.csl\", .{ .memcpy_params = memcpy.get_params(pe_x), .pe_y = pe_y,",
         "        .recv_color = if (below) recvN else recvS, .recv2_color = if (is_root) recvN else cZ,",
         "        .send_color = if (above) sendS else sendN, .is_root = is_root, .has_up = has_up, .has_down = has_down });",
         "      if (pe_y < root) { @set_color_config(pe_x, pe_y, sendS, .{ .routes = .{ .rx = .{RAMP}, .tx = .{SOUTH} } }); }",
         "      if (pe_y > 0 and pe_y <= root) { @set_color_config(pe_x, pe_y, recvS, .{ .routes = .{ .rx = .{NORTH}, .tx = .{RAMP} } }); }",
         "      if (pe_y > root) { @set_color_config(pe_x, pe_y, sendN, .{ .routes = .{ .rx = .{RAMP}, .tx = .{NORTH} } }); }",
         "      if (pe_y < height - 1 and pe_y >= root) { @set_color_config(pe_x, pe_y, recvN, .{ .routes = .{ .rx = .{SOUTH}, .tx = .{RAMP} } }); }",
         "    }", "  }",
         f'  @export_name("W", [*]{T}, true); @export_name("x", [*]{T}, true); @export_name("y", [*]{T}, true);',
         '  @export_name("tsc", [*]u32, true); @export_name("f_run", fn()void);', "}"]
    open(f"{outdir}/layout.csl", "w").write("\n".join(L) + "\n")
    R = f'''import argparse, json, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="out"); ap.add_argument("--cmaddr", default=None)
args = ap.parse_args()
P, M, N, Mt, Nt, root = {P}, {M}, {N}, {Mt}, {Nt}, {root}
DT = np.{"float16" if dtype == "f16" else "float32"}; MT = MemcpyDataType.{"MEMCPY_16BIT" if dtype == "f16" else "MEMCPY_32BIT"}
def to_host(a): return a.ravel().view(np.uint16).astype(np.uint32) if DT == np.float16 else a.ravel()
rng = np.random.default_rng(0); x = rng.standard_normal(M).astype(np.float32); W = rng.standard_normal((M, N)).astype(np.float32)
runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
W_s, x_s, y_s, T_s = (runner.get_id(n) for n in ("W", "x", "y", "tsc"))
runner.load(); runner.run()
Wb = np.zeros((P, P, Mt * Nt), DT); xb = np.zeros((P, P, Mt), DT)
for py in range(P):
    for px in range(P):
        Wb[py, px] = W[py*Mt:(py+1)*Mt, px*Nt:(px+1)*Nt].astype(DT).ravel(); xb[py, px] = x[py*Mt:(py+1)*Mt].astype(DT)
runner.memcpy_h2d(W_s, to_host(Wb), 0, 0, P, P, Mt * Nt, streaming=False, data_type=MT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.memcpy_h2d(x_s, to_host(xb), 0, 0, P, P, Mt, streaming=False, data_type=MT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.launch("f_run", nonblock=False)
y_raw = np.zeros(P * P * Nt, np.uint32 if DT == np.float16 else np.float32)
runner.memcpy_d2h(y_raw, y_s, 0, 0, P, P, Nt, streaming=False, data_type=MT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
yb = (y_raw.astype(np.uint16).view(np.float16).astype(np.float32) if DT == np.float16 else y_raw).reshape(P, P, Nt)
T = np.zeros(P * P * 3, np.uint32); runner.memcpy_d2h(T, T_s, 0, 0, P, P, 3, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.stop()
y = np.concatenate([yb[root, px] for px in range(P)]); ref = x @ W
mask = np.abs(ref) > 1; rel = (np.abs(y - ref)[mask] / np.abs(ref)[mask]).max()
eps = 2.0 ** -11 if DT == np.float16 else 2.0 ** -24
print("max rel error (|ref|>1):", rel, " tol 10*sqrt(M)*eps =", 10 * np.sqrt(M) * eps)
T = T.reshape(P, P, 3); cycles = T[:, :, 0].astype(np.uint64) | (T[:, :, 1].astype(np.uint64) << 16) | (T[:, :, 2].astype(np.uint64) << 32)
print("cycles (per-PE end-start): max", int(cycles.max()), "min", int(cycles.min()), " root row:", root)
'''
    open(f"{outdir}/run.py", "w").write(R)
    open(f"{outdir}/build.sh", "w").write(f"#!/bin/bash\nset -e\ncslc ./layout.csl --arch wse3 --fabric-dims={P + 7},{P + 2} --fabric-offsets=4,1 --memcpy --channels=1 -o out\ncs_python run.py --name out\n")
    if arch == "wse3-hw": open(f"{outdir}/HW_DIALECT", "w").write("")
    return Mt, Nt

if __name__ == "__main__":
    ROOT = "/mnt/user-data/outputs/gemv_3col"
    for (P, n) in ((8, 64), (8, 128), (8, 256), (8, 512), (256, 4096)):
        for dtype in ("f16", "f32"):
            for arch, tree in (("wse3-sim-1.4", "sim"), ("wse3-hw", "hw")):
                out = f"{ROOT}/{tree}/col3_gemv_chain_unrolled_{P}x{P}_{n}_{dtype}"
                print(out, emit(P, n, n, dtype, arch, out))
