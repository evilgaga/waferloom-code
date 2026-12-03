# 同精度对照（2026-12-01）

规则（Xulu，2026-11-30）：基线只对比最强的一个；精度不同就补实验，论文里不写跨精度比。
下面每行是一个需要同精度数的对照。我方包全部在 `batch4/hw/`，过执行器与资源 lint（`python compiler/csl_lint.py`）。
运行：`cd experiments/batch4 && REP=1 bash run_all.sh f16 ; REP=2 bash run_all.sh f16`（`f16` 过滤器只跑下表的包）。
f16 包的判错用**相对误差 ≤ 1e-2**（`expected_store` 是 f32 numpy，run.py 的绝对阈值是 f32 的）。

| 内核 | 最强基线（精度，已有数） | 我方包（f16） | 基线还缺的数 |
|---|---|---|---|
| GEMM n=64 | WaferLLM MeshGEMM f16 6,044（col1 重跑，CS-3 8×8） | `gemm_generic_cyclic_8x8_64_tiles_f16` | 无 |
| GEMM n=128 | WaferLLM MeshGEMM f16 19,032（同上） | `gemm_generic_cyclic_8x8_128_tiles_f16`（lint W10 36 KB，f32 版 17 KB 数据链接失败，f16 数据 8.7 KB，预计能链接）；若链接失败则 `role_gemm_8x8_128_stagger` 的 f16 版（待生成） | 无 |
| GEMV 64×64 | WaferLLM MeshGEMV f16 238.6（CS-3 8×8） | 已有 bine f16 392（batch2）；补 `gemv_twolevel2_8x8_64_f16_taskproto`、`gemv_kary3_8x8_64_f16_taskproto` 分离树与载体 | 无 |
| SpMM 512² d05 | CereSpMM csr_fp16（f16 乘 f32 累加）Nt=8 104,416（服务器 `baselines/community/CereSpMM/csr_fp16`） | `spmm_csr_8x8_512_d05_N{8,16,32}_binary_f16` | CereSpMM Nt=16、Nt=32（BASELINES.md §1 的构建命令，改 Nt） |
| SpMM 512² plaw12 | 同上，CereSpMM 用同一矩阵文件 | `spmm_csr_8x8_512_plaw12_N{8,16,32}_binary_f16` | CereSpMM plaw12 Nt=8/16/32 |

同精度已经满足、不需要补的：Cholesky（官方 f32）、SpMV（HLRS f32）、3D stencil（官方 25-pt f32）、LU（社区 LU f32）、方程 stencil（Tungsten f32）。

结果写回 `results_v1/results_hw_rep{1,2}.csv`；CereSpMM 的数写 `baselines/results/baselines_hw.csv`（列：code、matrix、Nt、cycles、window）。
