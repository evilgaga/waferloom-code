"""
baselines/patch_timing.py -- add per-PE cycle counters to the official csl-examples benchmarks so they report the SAME
number as our packages: per-PE (end - start) tsc, host prints  "cycles: max M min m"  (2026-11-26).

    python baselines/patch_timing.py [--src official_v1.4.0] [--out official_timed]

Produces official_timed/<name>/ as a patched COPY of official_<ver>/benchmarks/<name>/ (sources untouched) with:
  pe.csl       <time> module, tsc_start taken at the kernel entry, tsc_end at the PE's final unblock_cmd_stream,
               difference in 3 x u32 exported as "tsc" (same layout as our emitters: emit_df_unrolled / emit_role)
  layout.csl   @export_name("tsc", ...)
  run.py       the official run.py (kept as run_official.py) plus the d2h of "tsc" and the two lines our run_all.sh parses:
                   max abs error ...      cycles: max ... min ...
  build.sh     cslc line with the P / tile sizes taken from the environment (see run_all.sh)

Timing WINDOW per benchmark (read before comparing):
  cholesky            f_chol entry -> the PE's "fringe moved past me" exit in main().  Inputs are resident (memcpy'd
                      before f_chol), same window as ours.  The LAST PE to finish is the bottom-right diagonal one.
  gemm-collectives_2d main() entry (step 0) -> f_exit.  Inputs resident (A, B memcpy'd before main).  Same window
                      as ours.  Note the official kernel is SUMMA with the collectives_2d library (f32).
  gemv-collectives_2d main() entry -> f_exit.  THIS WINDOW INCLUDES the on-chip scatter of x and b from PE (0,0) and
                      the gather of y to the corner PE (the official program distributes its inputs on chip); our
                      GEMV packages start with x resident on every PE.  A second counter "tsc2" starts at the
                      compute task (after the broadcast of x) so the compute + reduce + gather part can be read
                      separately: cycles2 in the output.
"""
import os, re, sys, shutil, argparse

HERE = os.path.dirname(os.path.abspath(__file__))

TSC_DECL = '''
// ---- timing (baselines/patch_timing.py): per-PE end - start, same layout as the wafer_compiler packages ----
const timestamp = @import_module("<time>");
var tsc = @zeros([3]u32); var tsc_start = @zeros([3]u16); var tsc_end = @zeros([3]u16);
var tsc_ptr: [*]u32 = &tsc;
fn tsc_begin() void { timestamp.enable_tsc(); timestamp.get_timestamp(&tsc_start); }
fn tsc_finish() void {
    timestamp.get_timestamp(&tsc_end);
    var borrow: u32 = 0;
    var i: i16 = 0;
    while (i < 3) : (i += 1) {
        const a: u32 = @as(u32, tsc_end[i]);
        const b: u32 = @as(u32, tsc_start[i]) + borrow;
        if (a >= b) { tsc[i] = a - b; borrow = 0; } else { tsc[i] = a + 65536 - b; borrow = 1; }
    }
}
'''
TSC2_DECL = '''
var tsc2 = @zeros([3]u32); var tsc2_start = @zeros([3]u16);
var tsc2_ptr: [*]u32 = &tsc2;
fn tsc2_begin() void { timestamp.get_timestamp(&tsc2_start); }
fn tsc2_finish() void {
    var borrow: u32 = 0;
    var i: i16 = 0;
    while (i < 3) : (i += 1) {
        const a: u32 = @as(u32, tsc_end[i]);
        const b: u32 = @as(u32, tsc2_start[i]) + borrow;
        if (a >= b) { tsc2[i] = a - b; borrow = 0; } else { tsc2[i] = a + 65536 - b; borrow = 1; }
    }
}
'''

HOST_TAIL = '''
# ---- timing read-back (baselines/patch_timing.py) ----
def _read_tsc(runner, name, w, h):
    T = np.zeros(h * w * 3, np.uint32)
    runner.memcpy_d2h(T, runner.get_id(name), 0, 0, w, h, 3, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
                      order=MemcpyOrder.ROW_MAJOR, nonblock=False)
    T = T.reshape(h, w, 3)
    return T[:, :, 0].astype(np.uint64) | (T[:, :, 1].astype(np.uint64) << 16) | (T[:, :, 2].astype(np.uint64) << 32)
'''


def sub1(txt, pat, rep, flags=0):
    new, n = re.subn(pat, rep, txt, count=1, flags=flags)
    assert n == 1, f"pattern not found: {pat[:60]}"
    return new


def patch_cholesky(d):
    pe = open(f"{d}/pe.csl").read()
    pe = sub1(pe, r'(const sys_mod = @import_module\( "<memcpy/memcpy>", memcpy_params\);\n)', r"\1" + TSC_DECL)
    # the PE's exit: the fringe has moved past it
    pe = sub1(pe, r'(    // WARNING: the user must unblock cmd color for every PE\n    sys_mod\.unblock_cmd_stream\(\);\n    return;)',
              r'    tsc_finish();\n\1')
    pe = sub1(pe, r'fn f_chol\(\) void \{\n  @activate\(main_task_id\);', 'fn f_chol() void {\n  tsc_begin();\n  @activate(main_task_id);')
    pe = sub1(pe, r'(  @export_symbol\(ptr_tile, "tile"\);)', r'\1\n  @export_symbol(tsc_ptr, "tsc");')
    open(f"{d}/pe.csl", "w").write(pe)
    la = open(f"{d}/launch.csl").read()
    la = sub1(la, r'(var ptr_tile : \[\*\]f32 = &tile;)', r'\1\nvar tsc = @zeros([3]u32);\nvar tsc_ptr: [*]u32 = &tsc;')
    la = sub1(la, r'(  @export_symbol\(ptr_tile, "tile"\);)', r'\1\n  @export_symbol(tsc_ptr, "tsc");')
    open(f"{d}/launch.csl", "w").write(la)
    ly = open(f"{d}/layout.csl").read()
    ly = sub1(ly, r'(  @export_name\("tile", \[\*\]f32, true\);)', r'\1\n  @export_name("tsc", [*]u32, true);')
    open(f"{d}/layout.csl", "w").write(ly)
    rp = open(f"{d}/run.py").read()
    rp = sub1(rp, r'\nrunner\.stop\(\)\n', HOST_TAIL + '\ncycles = _read_tsc(runner, "tsc", P, P)\nrunner.stop()\n')
    rp = sub1(rp, r'np\.testing\.assert_almost_equal\(result, L, decimal=2\)\n',
              'err = float(np.abs(result - L).max())\nprint("max abs error vs numpy:", err)\n'
              'mask = np.tril(np.ones((P, P), bool)).T          # PEs with px <= py (x = column index)\n'
              'print("cycles: max", int(cycles[mask].max()), "min", int(cycles[mask].min()), "| model: -")\n'
              'np.testing.assert_almost_equal(result, L, decimal=2)\n')
    os.replace(f"{d}/run.py", f"{d}/run_official.py"); open(f"{d}/run.py", "w").write(rp)
    open(f"{d}/build.sh", "w").write('''#!/bin/bash
# official cholesky (rank-1 right-looking, f32, static triangular layout) with per-PE timing.  N = P * Nt.
set -e
P=${P:-8}; NT=${NT:-8}
cslc ./layout.csl --arch wse3 --fabric-dims=$((P+7)),$((P+2)) --fabric-offsets=4,1 --params=P:$P,Nt:$NT --memcpy --channels=1 -o out
cs_python run.py --name out "$@"
''')


def patch_gemm(d):
    pe = open(f"{d}/pe.csl").read()
    pe = sub1(pe, r'(const sys_mod = @import_module\("<memcpy/memcpy>", memcpy_params\);\n)', r"\1" + TSC_DECL)
    pe = sub1(pe, r'(fn main\(\) void \{\n  @assert\(step < P\);\n(?:.*\n)*?  if \(step == 0\) \{\n)', r'\1    tsc_begin();\n')
    pe = sub1(pe, r'(task f_exit\(\) void \{\n)', r'\1  tsc_finish();\n')
    pe = sub1(pe, r'(  @export_symbol\(ptr_C, "C"\);)', r'\1\n  @export_symbol(tsc_ptr, "tsc");')
    open(f"{d}/pe.csl", "w").write(pe)
    ly = open(f"{d}/layout.csl").read()
    ly = sub1(ly, r'(  @export_name\("C", \[\*\]f32, true\);)', r'\1\n  @export_name("tsc", [*]u32, true);')
    open(f"{d}/layout.csl", "w").write(ly)
    rp = open(f"{d}/run.py").read()
    rp = sub1(rp, r'\nrunner\.stop\(\)\n', HOST_TAIL + '\ncycles = _read_tsc(runner, "tsc", w, h)\nrunner.stop()\n')
    rp = sub1(rp, r'np\.testing\.assert_allclose\(C_expected, C, rtol=1e-05, atol=1e-06\)\n',
              'print("max abs error vs numpy:", float(np.abs(C_expected - C).max()))\n'
              'print("cycles: max", int(cycles.max()), "min", int(cycles.min()), "| model: -")\n'
              'np.testing.assert_allclose(C_expected, C, rtol=1e-05, atol=1e-06)\n')
    os.replace(f"{d}/run.py", f"{d}/run_official.py"); open(f"{d}/run.py", "w").write(rp)
    open(f"{d}/build.sh", "w").write('''#!/bin/bash
# official 2D GEMM (SUMMA over the collectives_2d library, f32) with per-PE timing.  M = K = N = P * T.
set -e
P=${P:-8}; T=${T:-8}
cslc --arch=wse3 ./layout.csl --fabric-dims=$((P+7)),$((P+2)) --fabric-offsets=4,1 --params=P:$P,Mt:$T,Kt:$T,Nt:$T --memcpy --channels=1 -o out
cs_python run.py --name out "$@"
''')


def patch_gemv(d):
    pe = open(f"{d}/pe.csl").read()
    pe = sub1(pe, r'(const sys_mod = @import_module\("<memcpy/memcpy>", memcpy_params\);\n)', r"\1" + TSC_DECL + TSC2_DECL)
    pe = sub1(pe, r'(fn main\(\) void \{\n)', r'\1  tsc_begin();\n')
    pe = sub1(pe, r'task compute\(\) void \{\n', 'task compute() void {\n  tsc2_begin();\n')
    pe = sub1(pe, r'(task f_exit\(\) void \{\n)', r'\1  tsc_finish();\n  tsc2_finish();\n')
    pe = sub1(pe, r'(  @export_symbol\(ptr_y, "y"\);)', r'\1\n  @export_symbol(tsc_ptr, "tsc");\n  @export_symbol(tsc2_ptr, "tsc2");')
    open(f"{d}/pe.csl", "w").write(pe)
    ly = open(f"{d}/layout.csl").read()
    ly = sub1(ly, r'(  @export_name\("y", \[\*\]f32, true\);)', r'\1\n  @export_name("tsc", [*]u32, true);\n  @export_name("tsc2", [*]u32, true);')
    open(f"{d}/layout.csl", "w").write(ly)
    rp = open(f"{d}/run.py").read()
    rp = sub1(rp, r'\nrunner\.stop\(\)\n', HOST_TAIL + '\ncycles = _read_tsc(runner, "tsc", kernel_cols, kernel_rows)\ncycles2 = _read_tsc(runner, "tsc2", kernel_cols, kernel_rows)\nrunner.stop()\n')
    rp = sub1(rp, r'np\.testing\.assert_allclose\(y, y_expected, atol=0\.01, rtol=0\)\n',
              'print("max abs error vs numpy:", float(np.abs(y - y_expected).max()))\n'
              'print("cycles: max", int(cycles.max()), "min", int(cycles.min()), "| model: -")\n'
              'print("cycles2 (from compute, after the scatter/broadcast of x): max", int(cycles2.max()), "min", int(cycles2.min()))\n'
              'np.testing.assert_allclose(y, y_expected, atol=0.01, rtol=0)\n')
    os.replace(f"{d}/run.py", f"{d}/run_official.py"); open(f"{d}/run.py", "w").write(rp)
    open(f"{d}/build.sh", "w").write('''#!/bin/bash
# official 2D GEMV (collectives_2d: scatter x, broadcast, local fmacs, reduce along rows, gather y; f32) with timing.
# matrix is (P*T) x (P*T) on a P x P kernel.
set -e
P=${P:-8}; T=${T:-8}
cslc --arch=wse3 ./layout.csl --fabric-dims=$((P+7)),$((P+2)) --fabric-offsets=4,1 --params=kernel_rows:$P,kernel_cols:$P,matrix_rows:$((P*T)),matrix_cols:$((P*T)) --memcpy --channels=1 -o out
cs_python run.py --name out "$@"
''')


PATCHES = {"cholesky": patch_cholesky, "gemm-collectives_2d": patch_gemm, "gemv-collectives_2d": patch_gemv}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default="official_v1.4.0"); ap.add_argument("--out", default="official_timed")
    a = ap.parse_args()
    for name, fn in PATCHES.items():
        src = os.path.join(HERE, a.src, "benchmarks", name); dst = os.path.join(HERE, a.out, name)
        if os.path.isdir(dst): shutil.rmtree(dst)
        shutil.copytree(src, dst); fn(dst)
        print(f"{dst}: patched from {a.src} (pe.csl, layout.csl, run.py [original kept as run_official.py], build.sh)")


if __name__ == "__main__": main()
