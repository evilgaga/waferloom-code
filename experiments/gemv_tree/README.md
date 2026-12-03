# GEMV reduction-tree search (2026-11-23)

Pipeline (no tree-specific code anywhere downstream of the tree object):
  reduce_egraph.py  R12 associativity rule (IR1, egglog): every interval bracketing of the partial sum is one e-class
  reduce_tree.py    Node = bracketing x placement (holder of every internal node); families + exhaustive/local search;
                    gemv_tree() lowers a tree to a dataflow.DFSchedule
  compiler/expand_df.expand_dataflow_segments   static pass-through segment routes, <= 6 receive colors per PE
  compiler/emit_df_unrolled                     lean (unrolled) carrier, unchanged
  compiler/cost_dag.simulate(HOP_PT=, contention=True)   per-hop pass-through latency + link/port serialisation
  compiler/gemv_tree_search.py                  calibration on the 5 CS-3 f16 unrolled-chain points, then search
  compiler/gen_gemv_tree.py                     emits sim/ and hw/ packages, numpy-checked

Outputs here: 8x8 M=N=64, f16 and f32, both dialects, four trees each:
  searched   ((0+*(1+*2))+*(*(3+*(*4+5))+(*6+7)))   exhaustive optimum over 328,010 interval trees (model: 244 cycles f16)
  twolevel2  WaferLLM's two-tree                                                          (model: 341)
  binary     balanced binary, left accumulator                                            (model: 307)
  kary3      balanced 3-ary                                                               (model: 288)
Model reference points (CS-3, f16, 8x8 n=64): our unrolled chain 415 measured (model 405); WaferLLM hand-written 238.6.
Run: build.sh in each dir (cslc + cs_python run.py); compare max cycles across the four trees -- the ranking is the test.
HOP_PT (pass-through per-hop latency) is NOT calibrated; the 8x8 trees have max_dist <= 4 so the ranking is insensitive
to it, the 256^2 prediction (1,187-6,857 for HOP_PT 1-45) is not.
