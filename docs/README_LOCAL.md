# wafer_compiler — local working copy (2026-11-17)

Hardware-aware algorithm search for dense linear algebra on Cerebras WSE-3:
algorithm IR (egglog equality saturation) -> mapping IR -> cost model -> CSL compiler.

This tree mirrors the layout the code was developed in (the old container root was `/home/claude`;
every `sys.path.insert(0, "/home/claude...")` has been rewritten to `_ROOT` / `_HERE`, computed
from each file's own location, so the tree can live anywhere).  Everything compiles with
`python -m py_compile`; `compiler/cost_dag.py` and `bnb/bnb.py` were run from this tree as a smoke test.

## Dependencies
    pip install numpy egglog          # egglog only for the IR1 / rulesynth scripts
    Cerebras SDK 1.4.0 (cslc, cs_python) for anything under experiments/ or compiler/out_* that you want to re-run.
    The Cerebras SDK is Linux-only: run the generators (gen_*.py / regen_*.py) anywhere, build/run on the SDK box.

## Layout -> cost model layers
| path | role |
|---|---|
| `pe_model.py` | layer-0 PE-kernel model: `cycles / best / fit / gamma_v2` (pe_bench fits) |
| `compiler/localgen.py` | kernel-form choice at codegen: `cost_rowfmacs / cost_dsrmap / cost_outer`, `choose_gemm_form`, kernel library |
| `schedule_v4.py` | layer-1 analytic GEMM mapping models: `HW` (`gamma_for`, `link_per_elem`, `step_overhead`), `analytic_circulation_cost`, `analytic_3d_cost`, `search` |
| `collectives.py` | collective closed forms (star/chain/tree/two_phase/auto_gen) and `lower_bound`; STAGE/TR constants |
| `fabric.py` | resource model: ARCH_RULES (wse2 / wse3-sim-1.4 / wse3-hw), colors as objects, `SwitchColor`, `colors_and_phases` |
| `dataflow.py` | layer-2 dataflow schedules: `DFSchedule.cost` (sync per-step), `cost_async`, `trsm_2d`, `chol_2d`, `chol_25d`, `gemv`, `chol_rank1` |
| `compiler/cost_calibrated.py` | per-step calibrated model, H=233/hop, LINK=19.94/word (5 CS-3 Cholesky points) |
| `compiler/cost_dag.py` | event / critical-path model with per-PE serialisation; HOP=300, LINK_W=20, TASK=200 (8 CS-3 Cholesky points) |
| `lower_bounds.py`, `bnb/bnb.py` | Loomis–Whitney certificates; certificate-driven branch-and-bound over the GEMM family |
| `costmodel_v1.py`, `fit_formulas.py`, `chol_25d.py`, `compare_*` | earlier / auxiliary models kept for reference |

## Compiler (code generation)
| path | role |
|---|---|
| `compiler/emit_interp.py` | interpreter carrier (instruction table + dispatch; ops 1–17 incl. MATVEC/PIVOT/SCALE/GER; f32/f16) |
| `compiler/expand_df.py` | lowering of DF schedules: relay / multicast / switched, queue-budget split |
| `compiler/emit_df_unrolled.py`, `emit_gemv_unrolled.py`, `emit_gemv_tree_unrolled.py` | lean (compile-time unrolled) carriers |
| `compiler/emit_csl.py`, `emit_meshgemm_big.py`, `emit_3dcirc_big.py` | MeshGEMM-structure and 3D-circulation GEMM emitters (8x8 and 256^2 rule tables) |
| `compiler/interp_numpy.py`, `reference.py`, `selfcheck.py`, `csl_lint.py` | numpy executor of the interpreter program, references, generated-text self-checks |
| `compiler/gen_*_3col.py`, `gen_lean.py`, `gen_prim_bench.py`, `regen_*.py` | experiment generators (write into `compiler/out_*` or `OUTROOT`) |
| `compiler/hw/`, `compiler/out_*` | generated CSL + host scripts + initial/expected stores for the v9–v13 runs |

## IR layer (egglog) and tests
`dist_egraph.py`, `trsm_egraph.py`, `chol_egraph.py`, `mapped*.py`, `layered_tri.py`, `exp_*.py`, `test_*.py`
with their console outputs in `logs/`.  `rulesynth/` = rule synthesis (flip-graph Strassen rediscovery,
triangular grammar enumeration, egglog derivability).  `figures/` = e-graph / mapping drawings.

## Experiments (generated code that was run on the simulator / CS-3)
| path | what |
|---|---|
| `experiments/gemm_3col/` | GEMM three-column: col1 WaferLLM hand-written (`col1_waferllm/run_col1.sh`), col2 their strategy + our generator, col3 our 3D c=4; 8x8 and 256^2, f32/f16.  Large `A.npy/B.npy` inputs removed — regenerate with `make_inputs.py`. |
| `experiments/gemv_3col/`, `experiments/chol_3col/` | GEMV and Cholesky three-column runs (interpreter + lean carriers; `chol_3col/col1` has `add_timing.py` patch for the official example) |
| `experiments/spada_test*/` | SpaDA-backend trials |
| `pe_bench/pe_bench_v1..v4/` | single-PE kernel benchmarks and fits (v4 = primitive rates matvec/ger/scale/pivot) |
| `docs_3d_vs_meshgemm.html` | interactive explainer: 3D c=4 vs MeshGEMM |

Older package snapshots (wafer_compiler_pkg_v2 … v12) were not copied; v13 is the current one and is what `compiler/` is.
