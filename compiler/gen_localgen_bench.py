import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Single-PE benchmarks of the generator's output (compile + correctness + cycles on both stacks).
Variants: {dsrmap, rowfmacs} x {NN: C += A B, NT: C -= A B^T} x shapes.  Operands live in one `store`
array at fixed offsets, exactly as in the interpreter PE program."""
import os, json, sys
sys.path.insert(0, _HERE)
import localgen as LG
ROOT = _ROOT + "/pe_bench/pe_bench_v4/out_localgen"
SHAPES = ((8, 8, 8), (16, 16, 16), (8, 64, 8), (2, 32, 128))
REPS = 20
def kernel_text(form, kind, bm, bk, bn):
    d = LG.Decls()
    A, C = LG.rowmajor(bm, bk), LG.rowmajor(bm, bn)
    B = LG.rowmajor(bk, bn) if kind == "nn" else LG.rowmajor(bn, bk).T
    txt, used = LG.gemm("kern", A, B, C, +1 if kind == "nn" else -1, "wse3-hw", d, form=form)
    assert used == form
    return LG.DSR_DECLS + "\n" + d.text() + "\n\n" + txt
PE = '''// localgen single-PE benchmark: {form} {kind} bm={bm} bk={bk} bn={bn}
param memcpy_params;
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
const timestamp = @import_module("<time>");
const REPS: i16 = {reps};
var store = @zeros([{words}]f32);
var tmp = @zeros([{bmbn}]f32);
var tsc = @zeros([3]u32); var tsc_start = @zeros([3]u16); var tsc_end = @zeros([3]u16);
var store_ptr: [*]f32 = &store; var tsc_ptr: [*]u32 = &tsc;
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
    while (k < REPS) : (k += 1) {{ kern({C_off}, {A_off}, {B_off}); }}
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
  @export_name("store", [*]f32, true);
  @export_name("tsc", [*]u32, true);
  @export_name("f_run", fn()void);
}
'''
RUN = '''import argparse, json, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="out"); ap.add_argument("--cmaddr", default=None)
args = ap.parse_args()
cfg = json.load(open("cfg.json")); bm, bk, bn, reps, kind = cfg["bm"], cfg["bk"], cfg["bn"], cfg["reps"], cfg["kind"]
rng = np.random.default_rng(0)
A = rng.standard_normal((bm, bk)).astype(np.float32)
B = rng.standard_normal((bk, bn) if kind == "nn" else (bn, bk)).astype(np.float32)
store = np.zeros(cfg["words"], np.float32)
store[cfg["A_off"]:cfg["A_off"] + bm * bk] = A.ravel(); store[cfg["B_off"]:cfg["B_off"] + B.size] = B.ravel()
runner = SdkRuntime(args.name, cmaddr=args.cmaddr); S_s, T_s = runner.get_id("store"), runner.get_id("tsc")
runner.load(); runner.run()
runner.memcpy_h2d(S_s, store, 0, 0, 1, 1, cfg["words"], streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.launch("f_run", nonblock=False)
out = np.zeros(cfg["words"], np.float32); runner.memcpy_d2h(out, S_s, 0, 0, 1, 1, cfg["words"], streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
T = np.zeros(3, np.uint32); runner.memcpy_d2h(T, T_s, 0, 0, 1, 1, 3, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.stop()
cycles = int(T[0]) | (int(T[1]) << 16) | (int(T[2]) << 32)
C = out[cfg["C_off"]:cfg["C_off"] + bm * bn].reshape(bm, bn)
ref = reps * (A @ B) if kind == "nn" else -reps * (A @ B.T)
err = float(np.abs(C - ref).max()); flops = 2 * bm * bk * bn
print(f"{cfg['form']} {kind} bm={bm} bk={bk} bn={bn}: max err {err:.2e}  cycles/tile {cycles / reps:.1f}  cycles/flop {cycles / reps / flops:.3f}")
json.dump({"cycles_per_flop": cycles / reps / flops, "err": err}, open("result.json", "w"))
'''
if __name__ == "__main__":
    n = 0
    for form in ("dsrmap", "rowfmacs"):
        for kind in ("nn", "nt"):
            for (bm, bk, bn) in SHAPES:
                A_off, B_off, C_off = 0, bm * bk, bm * bk + bk * bn
                words = C_off + bm * bn
                d = f"{ROOT}/{form}_{kind}_{bm}x{bk}x{bn}"; os.makedirs(d, exist_ok=True)
                open(f"{d}/pe.csl", "w").write(PE.format(form=form, kind=kind, bm=bm, bk=bk, bn=bn, reps=REPS, words=words, bmbn=bm * bn, kernels=kernel_text(form, kind, bm, bk, bn), C_off=C_off, A_off=A_off, B_off=B_off))
                open(f"{d}/layout.csl", "w").write(LAYOUT); open(f"{d}/run.py", "w").write(RUN)
                json.dump({"form": form, "kind": kind, "bm": bm, "bk": bk, "bn": bn, "reps": REPS, "words": words, "A_off": A_off, "B_off": B_off, "C_off": C_off}, open(f"{d}/cfg.json", "w"))
                open(f"{d}/build.sh", "w").write("#!/bin/bash\nset -e\ncslc ./layout.csl --arch wse3 --fabric-dims=8,3 --fabric-offsets=4,1 --memcpy --channels=1 -o out\ncs_python run.py --name out\n")
                n += 1
    open(f"{ROOT}/run_all.sh", "w").write("#!/bin/bash\nfor d in */; do (cd $d && bash build.sh 2>&1 | tail -1); done\n")
    print("generated", n, "localgen benchmarks under", ROOT)
