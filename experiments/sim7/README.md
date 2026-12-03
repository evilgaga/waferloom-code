# sim7：再加四个有外部基线的内核（2026-12-01）

图 7 每个内核一根柱，现在只有九根。这里补四项，每项都是"我方包 + 同一模拟器上的基线命令"（`BASELINES.md`），口径同 sim6（模拟器，两种方言，`DIALECT=hw bash run_all.sh`）。CG / power method / BiCGSTAB 不做。

| 项 | 我方包（`packages_hw.txt`） | 基线 | 回答 |
|---|---|---|---|
| R 归约原语 allreduce | `allreduce_{chain,binary,bine,searched}_16x16_B256`、`allreduce_{chain,searched}_8x8_B256`（新生成器 `compiler/gen_allreduce.py`） | CereBench（LLNL）chain / XY two-phase（Tungsten，16×16，B=256）与 ring（CSL）；SpaDA `samples/spatial/collectives`（chain / tree / twophase 2D）；HPDC'24 | 树搜索对固定模式的差距，在纯通信上 |
| S 3D 7 点列 stencil | `stencil_col_8x8_Z64_T2`（已有 `stencil_col_8x8_Z64_T10` 真机 10,564） | 官方 `7pt-stencil-spmv`（单次 spmv 计时）、GLOW `stencil_3d_7pts`、EPCC diffusion（MLIR→CSL 编译器）、SpaDA laplacian（GT4Py→CSL 编译器） | 同口径的 7 点对照；编译器对编译器 |
| M Matrix Market 输入的 SpMV | `spmv_mtx_8x8_512_{d05,plaw12}_searched`（与 batch4 的 d05 搜索点 expected_store 逐字节相同，真机 10,823 可直接用）、`spmv_mtx_8x8_512_rmat_{uniform,searched}`（`matrices/rmat_512.mtx`，R-MAT a=0.57 b=0.19 c=0.19，6,144 非零，这里生成） | 官方 `spmv-hypersparse`（任意 .mtx）、HLRS（已有 d05 / plaw12 数） | 第二个 SpMV 基线；偏斜矩阵上搜索的收益（模型：均匀切 26,544 对搜索点 6,754） |
| H 2D 9 点 stencil | batch6 A 的 `heateq9pt_8x8_t8_T10`（sim6 里有两种方言） | Belli 论文 `box2d-1r`（9 点 box，带 tsc，kernel 8×8，输入 64×64，iterations 10）、`star2d-1r`（5 点） | heat 一根柱的手写基线；Tungsten 之外的第二个 |

## 归约原语的设计
`gen_allreduce.py` 把 allreduce 写成块 DAG：每行按 `--tree` 归约到行持有者，行持有者沿列按 `--col-tree` 归约到根，根的块广播给所有 PE（调度器导出行投射与列投射，接收方用 `copy` 瓦片核落地；归约步是 `add` 瓦片核，收到的操作数直接流进 `@fadds`，即 §6 的 RECVADD 融合）。`searched` 用 `reduce_tree_search` 以这个 DAG 的 `cost_dag` 为代价，先搜行树（P=w）再搜列树（P=h）。
模型数（lean 常数，全 allreduce）：16×16 B=256 chain 10,780、binary 3,718、bine 3,578、searched 3,578（搜索停在 bine 家族，没找到更好的）；8×8 B=256 chain 5,484、searched 2,856。`chain` 是 CereBench chain 的形状放到我方载体上，用来分离"树"和"载体"两部分差距。

## 结果
`results_v1/results_sim_hwdialect.csv`；基线按 `BASELINES.md` 记到 `results_v1/baselines_sim7.csv`（code, config, cycles, window）。
