# WaferLoom

Hardware-aware search and compilation of static block dataflow for the Cerebras CS-3:
block equations -> block DAG with homes -> identity-closure search (e-graph + extractor) -> calibrated cost model ->
derived communication, routes and colours -> CSL through an unrolled or a role carrier -> generated tile kernels ->
five-stage verification.

Current results: [RESULTS.md](RESULTS.md).  Experiments to run on the server: [experiments/SERVER_QUEUE.md](experiments/SERVER_QUEUE.md).  Experiment ledger (kernels x baselines x status, every batch):
[experiments/README_experiments.md](experiments/README_experiments.md).

## Start here
    python wc.py -h                      every search / gen / check / ir subcommand
    python examples/syrk_example.py      a complete user program (syrk_example_zh.py: Chinese comments; gemm_rect_example.py)
    python tests/regress.py --quick      the regression suite

## Layout
| Path | Stage | What |
|---|---|---|
| `blockdag.py`, `tensor_stmt.py`, `stencil_eq.py`, `sparse.py` | 1 front ends | block equations, index statements, stencil equations, sparse products -> block DAG with homes; owner-computes scheduler |
| `spmv_egraph.py`, `spmv_extract.py`, `reduce_egraph.py`, `reduce_tree.py`, `gemm_egraph.py`, `identities_egraph.py`, `layering.py` | 2 search | identity rules in egglog, membership checks, the extractor (DP over column ranges x PE rectangles), reduction trees, 2.5D layering |
| `compiler/cost_dag.py`, `compiler/cost_calibrated.py`, `pe_model.py`, `experiments/fit_*.py` | 3 cost model | event simulation over the schedule; constants fitted on CS-3 packages |
| `compiler/expand_df.py`, `fabric.py`, `ring_colors.py`, `collectives.py` | 4 lowering | relays, multicasts, segments, colours, queues |
| `compiler/emit_df_unrolled.py`, `compiler/emit_role.py`, `compiler/emit_interp.py`, `compiler/emit_*.py` | 5 carriers | straight-line program per PE class; constant-size role program driven by descriptors; dedicated emitters (MeshGEMM, GEMV trees) |
| `tilegen.py`, `kernelgen.py`, `compiler/localgen.py` | 6 tile kernels | one loop structure -> CSL text, numpy semantics and cost formula |
| `compiler/interp_numpy.py`, `compiler/csl_tile_exec.py`, `compiler/csl_lint.py`, `compiler/check_*.py` | 7 verification | numpy schedule execution, instruction-level executor, CSL lint (DSR and memory budgets) |
| `agent/` | | LLM-written tile kernels and storage-format plugins (prompts, harness, the SELL-C submission) |
| `wc.py`, `autogen.py` | | CLI driver; one-call compile |
| `dataflow.py`, `schedule_v4.py`, `gemm_mapping.py`, `bnb/`, `lower_bounds.py`, `ir1/` | | mapping IR, analytic GEMM models, branch-and-bound, Loomis-Whitney bounds, the earlier algorithm-layer work |
| `pe_bench/` | | single-PE kernel benchmarks and fits |
| `experiments/` | | per batch: README (what each package answers), package list, run script, regeneration script, results |
| `baselines/` | | how every baseline was obtained (`SOURCES.txt`: repository + commit), timing patch, run scripts |
| `paper/` | | figure and number scripts of the paper; `PLACEHOLDER_VALUES.md` lists draft values still to be replaced |
| `reports/` | | result workbooks (2026-11-28) |

## What is not in this repository
- Generated packages (`experiments/*/hw`, `experiments/*/sim`, `compiler/out_*`), except those of the batches queued
  in `experiments/SERVER_QUEUE.md`, which are shipped so the server runs them as generated.  Regenerate the others with each batch's
  `regen.py` or the `GEN_CMD` recorded in it.  Regression stages 6-7 (`check_role`, lint) read `experiments/batch2/hw`,
  so regenerate batch2 first (`python experiments/batch2/regen.py`).
- Baseline source code: third-party repositories, fetched at the commits in `baselines/SOURCES.txt`.  The Cerebras Labs
  SDK (Tungsten) material is not redistributable.

## Dependencies
    pip install numpy egglog      (egglog for the *_egraph.py scripts and two regression stages)
    Cerebras SDK 1.4.0 (sim dialect) or cs_sdk-2.10 / the appliance (hw dialect) to build and run packages
