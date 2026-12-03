import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, "..", ".."))
"""Single-PE dense-kernel benchmark generator (WSE-3, SDK 1.4): several formulations of the local
tile GEMM C[bm x bn] += A[bm x bk] * B[bk x bn], one 1x1 layout per (variant, shape).  Each kernel
runs the tile op REPS times between two timestamps; the host prints cycles per tile and the
effective cycles/flop.  These numbers calibrate the PE-level cost model
    cycles = sum over DSD ops (O_dsd + elements / rate)
and decide which formulation the compiler emits for a given tile shape.

Variants:
  v1_rowfmacs : per (r, t): @fmacs(C[r,:], C[r,:], B[t,:], A[r,t])        -> bm*bk ops of length bn   (what we ship now)
  v2_outer    : per t: tmp[r,c] = A[r,t] (bcast over c) * B[t,c] (bcast over r) via @fmuls on 2-D
                mem4d DSDs, then @fadds(C, C, tmp)                           -> 2*bk ops of length bm*bn
  v3_rowdot   : per r: tmp[t,c] = A[r,t] (bcast over c) * B[t,c] via @fmuls (2-D), then reduce
                over t with bk-1 @fadds of length bn... (shown for comparison; bk+1 ops per row)
  v4_scalar   : plain scalar triple loop (what SpaDA generates)
"""
import os, json

VARIANTS = ("v1_rowfmacs", "v2_outer", "v3_rowdot", "v4_scalar")
SHAPES = ((8, 8, 8), (16, 16, 16), (32, 32, 32), (4, 8, 64), (8, 64, 8), (2, 32, 128))


def kernel(variant, bm, bk, bn, reps=20):
    body = {
        "v1_rowfmacs": f'''
    var r: i16 = 0;
    while (r < {bm}) : (r += 1) {{
        const C_row = @increment_dsd_offset(C_row0, r * {bn}, f32);
        var t: i16 = 0;
        while (t < {bk}) : (t += 1) {{
            @fmacs(C_row, C_row, @increment_dsd_offset(B_row0, t * {bn}, f32), A[r * {bk} + t]);
        }}
    }}''',
        "v2_outer": f'''
    var t: i16 = 0;
    while (t < {bk}) : (t += 1) {{
        // tmp[r][c] = A[r][t] * B[t][c]: A broadcast along c (stride 0), B broadcast along r (stride 0)
        const A_col = @increment_dsd_offset(A_col_bcast0, t, f32);        // |r,c| -> A[r*bk + t]
        const B_row = @increment_dsd_offset(B_row_bcast0, t * {bn}, f32);  // |r,c| -> B[t*bn + c]
        @fmuls(tmp_2d, A_col, B_row);
        @fadds(C_2d, C_2d, tmp_2d);
    }}''',
        "v3_rowdot": f'''
    var r: i16 = 0;
    while (r < {bm}) : (r += 1) {{
        const A_row = @increment_dsd_offset(A_row_bcast0, r * {bk}, f32);  // |t,c| -> A[r*bk + t]
        @fmuls(tmp_tc, A_row, B_2d);                                        // tmp[t][c] = A[r][t] * B[t][c]
        const C_row = @increment_dsd_offset(C_row0, r * {bn}, f32);
        var t: i16 = 0;
        while (t < {bk}) : (t += 1) {{
            @fadds(C_row, C_row, @increment_dsd_offset(tmp_row0, t * {bn}, f32));
        }}
    }}''',
        "v4_scalar": f'''
    var r: i16 = 0;
    while (r < {bm}) : (r += 1) {{
        var t: i16 = 0;
        while (t < {bk}) : (t += 1) {{
            const a: f32 = A[r * {bk} + t];
            var c: i16 = 0;
            while (c < {bn}) : (c += 1) {{
                C[r * {bn} + c] = C[r * {bn} + c] + a * B[t * {bn} + c];
            }}
        }}
    }}''',
    }[variant]
    return f'''// single-PE benchmark: {variant} bm={bm} bk={bk} bn={bn}
param memcpy_params: comptime_struct;
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
const timestamp = @import_module("<time>");
const REPS: i16 = {reps};
var A = @zeros([{bm * bk}]f32);
var B = @zeros([{bk * bn}]f32);
var C = @zeros([{bm * bn}]f32);
var tmp = @zeros([{max(bm * bn, bk * bn)}]f32);
var tsc = @zeros([3]u32); var tsc_start = @zeros([3]u16); var tsc_end = @zeros([3]u16);
var A_ptr: [*]f32 = &A; var B_ptr: [*]f32 = &B; var C_ptr: [*]f32 = &C; var tsc_ptr: [*]u32 = &tsc;

const C_row0 = @get_dsd(mem1d_dsd, .{{ .tensor_access = |c|{{{bn}}} -> C[c] }});
const B_row0 = @get_dsd(mem1d_dsd, .{{ .tensor_access = |c|{{{bn}}} -> B[c] }});
const tmp_row0 = @get_dsd(mem1d_dsd, .{{ .tensor_access = |c|{{{bn}}} -> tmp[c] }});
// 2-D views (mem4d); a dimension that does not appear in the index expression has stride 0 = broadcast
const C_2d = @get_dsd(mem4d_dsd, .{{ .tensor_access = |r, c|{{{bm}, {bn}}} -> C[r * {bn} + c] }});
const tmp_2d = @get_dsd(mem4d_dsd, .{{ .tensor_access = |r, c|{{{bm}, {bn}}} -> tmp[r * {bn} + c] }});
const A_col_bcast0 = @get_dsd(mem4d_dsd, .{{ .tensor_access = |r, c|{{{bm}, {bn}}} -> A[r * {bk}] }});
const B_row_bcast0 = @get_dsd(mem4d_dsd, .{{ .tensor_access = |r, c|{{{bm}, {bn}}} -> B[c] }});
const tmp_tc = @get_dsd(mem4d_dsd, .{{ .tensor_access = |t, c|{{{bk}, {bn}}} -> tmp[t * {bn} + c] }});
const A_row_bcast0 = @get_dsd(mem4d_dsd, .{{ .tensor_access = |t, c|{{{bk}, {bn}}} -> A[t] }});
const B_2d = @get_dsd(mem4d_dsd, .{{ .tensor_access = |t, c|{{{bk}, {bn}}} -> B[t * {bn} + c] }});

fn tile_gemm() void {{{body}
}}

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

fn f_run() void {{
    timestamp.enable_tsc();
    timestamp.get_timestamp(&tsc_start);
    var k: i16 = 0;
    while (k < REPS) : (k += 1) {{ tile_gemm(); }}
    finish();
}}

comptime {{
    @export_symbol(A_ptr, "A");
    @export_symbol(B_ptr, "B");
    @export_symbol(C_ptr, "C");
    @export_symbol(tsc_ptr, "tsc");
    @export_symbol(f_run);
}}
'''


LAYOUT = '''const memcpy = @import_module("<memcpy/get_params>", .{ .width = 1, .height = 1 });
layout {
  @set_rectangle(1, 1);
  @set_tile_code(0, 0, "pe.csl", .{ .memcpy_params = memcpy.get_params(0) });
  @export_name("A", [*]f32, true);
  @export_name("B", [*]f32, true);
  @export_name("C", [*]f32, true);
  @export_name("tsc", [*]u32, true);
  @export_name("f_run", fn()void);
}
'''

RUN = '''"""single-PE benchmark host: random A, B; run; check C against REPS * A@B; print cycles/tile and cycles/flop."""
import argparse, json, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="out"); ap.add_argument("--cmaddr", default=None)
args = ap.parse_args()
cfg = json.load(open("cfg.json")); bm, bk, bn, reps = cfg["bm"], cfg["bk"], cfg["bn"], cfg["reps"]
rng = np.random.default_rng(0)
A = rng.standard_normal((bm, bk)).astype(np.float32); B = rng.standard_normal((bk, bn)).astype(np.float32)
runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
A_s, B_s, C_s, T_s = (runner.get_id(n) for n in ("A", "B", "C", "tsc"))
runner.load(); runner.run()
runner.memcpy_h2d(A_s, A.ravel(), 0, 0, 1, 1, bm * bk, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.memcpy_h2d(B_s, B.ravel(), 0, 0, 1, 1, bk * bn, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.launch("f_run", nonblock=False)
C = np.zeros(bm * bn, np.float32); runner.memcpy_d2h(C, C_s, 0, 0, 1, 1, bm * bn, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
T = np.zeros(3, np.uint32); runner.memcpy_d2h(T, T_s, 0, 0, 1, 1, 3, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.stop()
cycles = int(T[0]) | (int(T[1]) << 16) | (int(T[2]) << 32)
err = float(np.abs(C.reshape(bm, bn) - reps * (A @ B)).max())
flops = 2 * bm * bk * bn
print(f"{cfg['variant']} bm={bm} bk={bk} bn={bn}: max err {err:.2e}  cycles/tile {cycles / reps:.1f}  cycles/flop {cycles / reps / flops:.3f}")
json.dump({"cycles_per_tile": cycles / reps, "cycles_per_flop": cycles / reps / flops, "err": err}, open("result.json", "w"))
'''


if __name__ == "__main__":
    root = _ROOT + "/pe_bench/pe_bench_v4/out"
    for v in VARIANTS:
        for (bm, bk, bn) in SHAPES:
            d = f"{root}/{v}_{bm}x{bk}x{bn}"; os.makedirs(d, exist_ok=True)
            open(f"{d}/pe.csl", "w").write(kernel(v, bm, bk, bn))
            open(f"{d}/layout.csl", "w").write(LAYOUT)
            open(f"{d}/run.py", "w").write(RUN)
            json.dump({"variant": v, "bm": bm, "bk": bk, "bn": bn, "reps": 20}, open(f"{d}/cfg.json", "w"))
            open(f"{d}/build.sh", "w").write("#!/bin/bash\nset -e\ncslc ./layout.csl --arch wse3 --fabric-dims=8,3 --fabric-offsets=4,1 --memcpy --channels=1 -o out\ncs_python run.py --name out\n")
    open(f"{root}/run_all.sh", "w").write("#!/bin/bash\n# runs every variant/shape, collects results.json lines\nfor d in */; do (cd $d && bash build.sh 2>&1 | tail -1); done\n")
    print("generated", len(VARIANTS) * len(SHAPES), "benchmarks under", root)
