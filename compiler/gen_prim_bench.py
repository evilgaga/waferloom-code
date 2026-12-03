import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""pe_bench_v4: single-PE benchmarks of the NEW local primitives the three-column experiments introduced, straight
from localgen's library text: matvec (DSR/@map), ger (row @fmacs), scale, pivot, add -- f32 and f16, Nt = 8 / 16.
These give the cost model its missing rates (GEMV and rank-1 Cholesky are otherwise uncalibrated)."""
import os, json, sys, re
sys.path.insert(0, _HERE)
import localgen as LG
ROOT = _ROOT + "/pe_bench/pe_bench_v4/out_prims"
REPS = 20
PE = '''// localgen primitive benchmark: {prim} {dtype} Nt={nt}
param memcpy_params;
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
const timestamp = @import_module("<time>");
const math = @import_module("<math>");
const REPS: i16 = {reps};
var store = @zeros([{words}]{T});
var tmp = @zeros([{ntnt}]{T});
var tsc = @zeros([3]u32); var tsc_start = @zeros([3]u16); var tsc_end = @zeros([3]u16);
var store_ptr: [*]{T} = &store; var tsc_ptr: [*]u32 = &tsc;
{kernels}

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
    while (k < REPS) : (k += 1) {{ {call}; }}
    finish();
}}
comptime {{
    @export_symbol(store_ptr, "store");
    @export_symbol(tsc_ptr, "tsc");
    @export_symbol(f_run);
}}
'''
LAYOUT = '''const memcpy = @import_module("<memcpy/get_params>", .{ .width = 1, .height = 1 });
layout {
  @set_rectangle(1, 1);
  @set_tile_code(0, 0, "pe.csl", .{ .memcpy_params = memcpy.get_params(0) });
  @export_name("store", [*]%s, true);
  @export_name("tsc", [*]u32, true);
  @export_name("f_run", fn()void);
}
'''
RUN = '''import argparse, json, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="out"); ap.add_argument("--cmaddr", default=None)
args = ap.parse_args(); cfg = json.load(open("cfg.json")); nt, reps, prim, dtype = cfg["nt"], cfg["reps"], cfg["prim"], cfg["dtype"]
DT = np.float16 if dtype == "f16" else np.float32; MT = MemcpyDataType.MEMCPY_16BIT if dtype == "f16" else MemcpyDataType.MEMCPY_32BIT
def to_host(a): return a.ravel().view(np.uint16).astype(np.uint32) if DT == np.float16 else a.ravel()
rng = np.random.default_rng(0); words = cfg["words"]
store = np.zeros(words, np.float32)
T = rng.standard_normal((nt, nt)); T = T @ T.T + nt * np.eye(nt)          # SPD tile for pivot/scale; any tile for the rest
store[0:nt*nt] = T.ravel(); store[nt*nt:nt*nt+nt] = rng.standard_normal(nt); store[nt*nt+nt:nt*nt+2*nt] = rng.standard_normal(nt); store[nt*nt+2*nt] = 2.0
runner = SdkRuntime(args.name, cmaddr=args.cmaddr); S_s, T_s = runner.get_id("store"), runner.get_id("tsc")
runner.load(); runner.run()
runner.memcpy_h2d(S_s, to_host(store.astype(DT)), 0, 0, 1, 1, words, streaming=False, data_type=MT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.launch("f_run", nonblock=False)
out_raw = np.zeros(words, np.uint32 if DT == np.float16 else np.float32)
runner.memcpy_d2h(out_raw, S_s, 0, 0, 1, 1, words, streaming=False, data_type=MT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
out = out_raw.astype(np.uint16).view(np.float16).astype(np.float32) if DT == np.float16 else out_raw
Tsc = np.zeros(3, np.uint32); runner.memcpy_d2h(Tsc, T_s, 0, 0, 1, 1, 3, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.stop(); cycles = int(Tsc[0]) | (int(Tsc[1]) << 16) | (int(Tsc[2]) << 32)
flops = {"matvec": 2*nt*nt, "ger": 2*nt*nt, "scale": nt, "pivot": nt, "add": nt}[prim]
# correctness: replay the primitive reps times in numpy on the same initial store
s = store.copy(); x = s[nt*nt:nt*nt+nt]; y0 = s[nt*nt+nt:nt*nt+2*nt].copy(); Tm = s[0:nt*nt].reshape(nt, nt).copy()
if prim == "matvec":
    exp = y0 + reps * (x @ Tm); got = out[nt*nt+nt:nt*nt+2*nt]
elif prim == "ger":
    exp = (Tm - reps * np.outer(x, x)).ravel(); got = out[0:nt*nt]
elif prim == "add":
    exp = y0 + reps * x; got = out[nt*nt+nt:nt*nt+2*nt]
elif prim == "scale":
    exp = Tm[:, 1] / 2.0 ** reps; got = out[nt*nt+nt:nt*nt+2*nt]           # column 1 scaled reps times by 1/piv=0.5, l holds the last
else:
    exp = None; got = None
err = float(np.abs(got - exp).max() / (np.abs(exp).max() + 1e-9)) if exp is not None else float("nan")
print(f"{prim} {dtype} Nt={nt}: rel err {err:.2e}  cycles/call {cycles / reps:.1f}  cycles/flop {cycles / reps / flops:.3f}")
json.dump({"cycles_per_call": cycles / reps, "cycles_per_flop": cycles / reps / flops, "err": err}, open("result.json", "w"))
'''
n = 0
for dtype in ("f32", "f16"):
    for nt in (8, 16):
        lib, _ = LG.kernel_library(nt, nt, nt, "wse3-hw", matvec_dims=(nt, nt), dtype=dtype)
        for prim, call in (("matvec", f"matvec({nt*nt+nt}, {nt*nt}, 0)"), ("ger", f"ger(0, {nt*nt}, {nt*nt})"),
                           ("scale", f"scale(0, {nt*nt+2*nt}, {nt*nt+nt}, 1)"), ("pivot", f"pivot(0, {nt*nt+nt}, {nt*nt+2*nt}, 1)"),
                           ("add", f"add_vec({nt*nt+nt}, {nt*nt})")):
            kern = lib + f"\nfn add_vec(y_off: i16, x_off: i16) void {{ var Y = @increment_dsd_offset(dsd_l{nt}_s1, y_off, {dtype}); @{'faddh' if dtype == 'f16' else 'fadds'}(Y, Y, @increment_dsd_offset(dsd_l{nt}_s1, x_off, {dtype})); }}"
            d = f"{ROOT}/{prim}_{dtype}_nt{nt}"; os.makedirs(d, exist_ok=True)
            words = nt * nt + 2 * nt + 1
            open(f"{d}/pe.csl", "w").write(PE.format(prim=prim, dtype=dtype, nt=nt, reps=REPS, words=words, ntnt=nt*nt, T=dtype, kernels=kern, call=call))
            open(f"{d}/layout.csl", "w").write(LAYOUT % dtype); open(f"{d}/run.py", "w").write(RUN)
            json.dump({"prim": prim, "dtype": dtype, "nt": nt, "reps": REPS, "words": words}, open(f"{d}/cfg.json", "w"))
            open(f"{d}/build.sh", "w").write("#!/bin/bash\nset -e\ncslc ./layout.csl --arch wse3 --fabric-dims=8,3 --fabric-offsets=4,1 --memcpy --channels=1 -o out\ncs_python run.py --name out\n")
            t = open(f"{d}/pe.csl").read(); assert t.count("{") == t.count("}") and "{{" not in t
            n += 1
open(f"{ROOT}/run_all.sh", "w").write("#!/bin/bash\nfor d in */; do (cd $d && bash build.sh 2>&1 | tail -1); done\n")
print("generated", n, "primitive benchmarks under", ROOT)
