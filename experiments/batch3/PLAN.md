# batch 3 实验计划（2026-11-28）

目标：把论文的四个空位填上（GEMM 硅片数、小规模差距的分解、稀疏的外部基线、搜索主张的硅片证据），外加两项可选。每项写清楚：回答什么问题、跑哪些包、判决规则、现状。

## A. 已在队列里的（`experiments/batch2/packages_hw.txt` 第 22–26 项）

| # | 包 | 问题 | 判决 |
|---|---|---|---|
| A1 | `role_gemm_{2x2_32,8x8_64,8x8_128}_stagger` | 两轴错峰能否绕开落地层 +4 词撕裂 | 三个都对 → GEMM 的 role 数进 B3 表；2×2 仍错 → 触发条件不止两轴并发，GEMM 改走 B4 |
| A2 | `role_chol_8x8_{64,128}_prof` | role 常数 +15% 的分解（ops / 协议桶，tsc 5 词） | 得到每级段头解析、等待、切换的周期占比 → 论文 §7 的"慢在哪"段 + 第二轮 role 优化的目标 |
| A3 | `chol_8x8_{64,128}_{ring,seg}`、`trsm_8x8_64_{ring,seg}`、`chol_generic_cyclic_8x8_128_tiles_ring`、`chol_mirror_band_8x8_128_tiles{,_ring}` | 颜色环 vs segments（同载体）；mirror_band 第一次穿透版 | ring − seg = ADV + 整线 drain − 换绑；mirror_band ring < cyclic ring → §15 对称折叠成立 |
| A4 | §19 十个 stencil 包（DSR 修复后重生成）、`stmt_sddmm`、`stmt_spgemm`（方言修复后重生成） | 方程 stencil 对 Tungsten；SDDMM / SpGEMM 首个硅片数 | 每时间步稳态周期对 Tungsten sim（heateq 7,724 / gray-scott 15,816 / swe 24,522 总周期按步折算） |
| A5 | `role_chol25d_c4_s02_8x8_{64,128}` | role 载体的 2.5D | 先要 cslc 报错原文，修好再跑 |

## B. 要新生成的

### B1 稀疏的外部基线（论文空位 3）

| 包 | 内容 | 命令 / 来源 |
|---|---|---|
| `cerespmm_csr_8x8_512_plaw12` | CereSpMM 的 csr_fp16 SpMM 在我们的 plaw12 矩阵上（他们的 SA-BB 布局 = 我们的默认坐标） | `baselines/community/CereSpMM/`，按其 README 构建，矩阵用 `sparse.sparse_matrix(512,"plaw:12",seed=0)` 导出 |
| `cerespmm_csr_8x8_512_d05` | 同上，elem:0.05 | 同上 |
| `official_hypersparse_512_d05` | 官方 spmv-hypersparse 在同一矩阵上 | csl-examples，口径记录（它的 y 分段 train） |
| `spmv_csr_8x8_512_plaw12_f16`、`_d05_f16` | 我们的 csr SpMV 按 f16 生成（`--dtype f16`，dtype 轴已有 GEMV 用过） | `python wc.py gen spmv --grid 8x8 --n 512 --pattern plaw:12 --format csr --split nnz --reorder nnzsnake --dtype f16 --arch hw --out ...` |

判决：同矩阵、同精度下的周期比；差距 >1.3× 就要解释（他们的 train 流水线 vs 我们的归约树）。

### B2 搜索主张的硅片证据（论文空位 4）

| 包 | 内容 | 命令 |
|---|---|---|
| `spmv_extract_<mtx>_8x8` × 3 个真实矩阵 | 提取器最优点 | `python spmv_extract.py --grid 8x8 --pattern mtx:<file>` 取 best，再 `wc.py gen spmv` 按它的切点/树生成（需要加 `--cuts` 参数：**未做**，半天） |
| `spmv_enum_<mtx>_8x8` × 3 | 枚举最优点（同矩阵） | `python wc.py search spmv --pattern mtx:<file> --reorder none,nnzsnake --split uniform,nnz` 取 best 生成 |
| 矩阵候选 | SuiteSparse 里 512–2048 行、非均匀行度的：`bcsstk` 系列之一、`west0497`、`gre_512`（`mtx:` 输入已支持，需要 scipy） | 选 3 个，提取器与枚举的模型差距 ≥5% 的优先 |

判决：硅片上提取器的点比枚举的点快，且差距大于两次重复测量的抖动（官方 hw≈sim 偏差 1.7–5.9%，用同包两次运行的差当噪声）。三个里 ≥2 个成立才写"找到枚举之外的更好点"；否则主张收窄为"覆盖 + 排序被硅片验证"。

### B3 规模走势补点

| 包 | 内容 |
|---|---|
| `role_chol_8x8_512` | n=512 role（官方同规模有数就比，没有就报绝对值与 n=256 的增长比） |
| `role_lu_8x8_256` | LU 的 n=256 点，与 chol 一起画摊薄曲线 |

### B4 GEMM 后备（A1 失败时）

| 包 | 内容 |
|---|---|
| `chol`-路径的展开 GEMM `gemm_generic_cyclic_8x8_{64,128}_tiles` | 展开载体的 GEMM（batch1 有 line_gemm，8×8 tiles 版没跑过硅片）；展开载体没有 role 的两轴 fabin 并发模式，若正确就有 GEMM 对 WaferLLM 的数 |

### B5 可选：真实矩阵上的格式混合

| 包 | 内容 |
|---|---|
| `spmv_auto_<mtx>` vs `spmv_csr_<mtx>` | auto（按瓦片选 csr/coo/dia）对单一 csr，校准后的模型说 dia 在带状上赢 8.6×，看混合矩阵上 auto 的收益 |

## C. 生成顺序与工作量

1. B4 两包：现成路径，10 分钟；先生成，A1 失败时直接上。
2. B1 的我方 f16 两包：10 分钟。CereSpMM / 官方的构建要在服务器上做（他们的 host 代码），估半天。
3. B2：先在模型里筛矩阵（1 小时），加 `--cuts` 参数（半天），生成 6 包。
4. B3 两包：n=512 的 role 包生成 + 镜像检查约 1 小时（镜像在 n=512 慢）。
5. B5 看 B2 的矩阵顺带生成。

## D. 每个包都要带的东西

`model.json`（预测）、`lowering.json`、`README.md`（口径：计时窗、精度、矩阵来源），跑完把 cycles 写进 `experiments/batch3/results_hw.csv`，同一包跑两次记噪声。
