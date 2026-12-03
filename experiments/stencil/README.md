# Class B/D additions (2026-11-24): iterated stencil, transpose, FFT

dataflow.py        set_repeat / unroll / steady_cost; stencil_2d (Jacobi 5-point, halo strips, repeat body);
                   transpose_2d (axis '2d' comms, L-shaped routes); fft_1d (cost object only, no kernel)
expand_df.py       expand_dataflow_segments: L-shaped (row-then-column) static routes for axis '2d'; body_start_sub
emit_interp.py     ops HALO 18, STENCIL 19, LOOPSTART 20, LOOPEND 21, TRANSPOSE 22; loop markers around the repeat
                   body; sends posted before receives in every round (halo exchange deadlocked otherwise)
emit_df_unrolled   lean carrier runs the body as a loop (iter counter, jump to the loop-head segment)
interp_numpy.py    executes the same tables incl. the loop; stencil/transpose semantics
localgen.py        halo / stencil (12 DSD ops) / transpose (mem4d) kernels; cost_stencil, cost_halo (UNCALIBRATED)
identities_egraph  R16-R22: stencil directional split, FFT DIT/DIF, block transpose, (AB)^T = B^T A^T
stencil_search.py  grid-shape search under the steady-state DAG cost

Generated (numpy-checked, selfcheck + csl_lint clean), sim/ and hw/ dialects, f32:
  stencil/jacobi5_8x8_64_T10_f32   64x64 field, 8x8 PEs, 10 iterations in a loop     8 colors, 20 PE classes
  stencil/jacobi5_4x4_32_T3_f32
  transpose/transpose_8x8_b8_f32   8x8 blocks of 8x8 through L-shaped routes          8 colors
Not yet run on the simulator or CS-3.  The stencil kernel is 12 passes over the tile; a fused 4-pass form
(mem4d strided accesses) is the obvious layer-0 improvement before comparing with the Tungsten Jacobi example.

## 9-point (2026-11-24, later)
dataflow.stencil9_2d / stencil_2d(diag=True): two-phase halo (E/W columns, then N/S rows extended with the received
halo endpoints = the corners), 4 receive colors per PE, body of 4 steps.  Ops HALO_EW 23, HALO_NS 24, STENCIL9 25;
kernel = 28 DSD ops (4 flattened diagonal shifts + strided wrap corrections; corners arrive inside the row strips).
  stencil/jacobi9_8x8_64_T10_f32, stencil/jacobi9_4x4_24x36_T3_f32 (non-square 6x9 tiles)   numpy error 0, lint clean
Driver: python wc.py gen stencil --grid 8x8 --field 64x64 --T 10 --diag --arch hw --out DIR
