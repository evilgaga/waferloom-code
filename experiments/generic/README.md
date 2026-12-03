# Generic front end + scheduler (blockdag.py, 2026-11-24)

Input = block-level equations in sequential order (cholesky_dag / trsm_dag / gemm_dag / lu_dag are the only
per-algorithm text: 6-10 lines each).  schedule(dag, h, w, place, b) derives dependencies (RAW/WAW/WAR with
in-place updates), owner-computes placement, ASAP levels, and ALL communication (row/column multicasts to the
actual consumers, anchor-relay for off-row/off-column consumers = the hand-written chol_2d trick as a rule).
Output = dataflow.DFSchedule -> the unchanged lean pipeline.

Packages here (8x8, n=64, b=8, f32, hw dialect), each checked at instruction level by the numpy executor
(check_package.py, using routes.json) and lint-clean:
  chol_generic_{cyclic,blocked}   vs LAPACK 9.5e-07     (hand-written chol_2d: 48 steps, 28,672 dest-words;
                                                          generic: 29 steps, 10,752 dest-words; DAG model 79.6k vs 91.0k relay-interp constants)
  trsm_generic_{cyclic,blocked}   vs solve  7.5e-09
  gemm_generic_{cyclic,blocked}   vs A@B    3.8e-06     (SUMMA-like schedule derived from C_ij += A_ik B_kj; no GEMM-specific code)
lu_dag schedules and costs (36 steps, 70 multicasts) but is not emitted: the 'lu', 'trsm_lu', 'trsm_ru' tile
kernels do not exist in localgen yet -- the one per-algorithm piece the generic path still needs.
Driver:  python wc.py gen dag --alg chol --place blocked --arch hw --out DIR ;  python wc.py search place --alg chol --n 128

## tilegen (2026-11-24, later): our own vectoriser for tile kernels
tilegen.py: a tile kernel is written once as scalar loops over affine accesses; the pass picks the vector loop
(innermost whose statements are elementwise/axpy -- never a reduction), proves it alias-free with interval
arithmetic on the loop bounds, interchanges when the innermost loop is a reduction, and emits one DSD builtin per
statement (runtime lengths via @set_dsd_length).  The same IR is interpreted in Python for the numpy executor and
the reference.  Library: lu, trsm_lu, trsm_ru, chol, trsm, trsmrt, gemm_add/sub, gemm_nt/gemm/syrk.
Op TILE 26 dispatches by kernel id; packages carry tiles.json.
  lu_generic_cyclic_8x8_64_f32_tiles         LU from equations + tilegen kernels, instruction-level err 1.5e-05 (|A|~64)
  chol/trsm/gemm_generic_..._tiles           same algorithms with tilegen kernels instead of the hand-written ones
Model cost per b=8 tile op (pe_model constants): chol hand-scalar 4,489 -> tilegen 1,512; trsm 1,331 -> 1,259;
gemm hand DSR/@map 1,376 vs tilegen 1,895 (tilegen has no DSR/@map form yet).  @set_dsd_length not yet tried on the SDK.
Driver: python wc.py gen dag --alg lu|chol|trsm|gemm [--tiles] ...
