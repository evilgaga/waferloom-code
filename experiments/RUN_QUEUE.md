# 全部实验清单与运行顺序（2026-11-30）

每个包的状态：**有数** = CS-3 已跑且数在报告里；**重跑** = 修复后重新生成，旧数作废或从未成功；**排队** = 已生成、没跑过；**待生成** = 这边还没生成；**服务器侧** = 基线代码在服务器构建。
数的口径：全部是 CS-3 8×8 PE 片上 tsc 计时窗（GEMV 为计算窗），来源列写明哪一批报告。所有包：`experiments/batch2/hw/`、`experiments/batch3/hw/`。

## 0. 运行顺序（服务器排队用）

| 顺序 | 组 | 包数 | 回答的问题 |
|---|---|---|---|
| 1 | §3 B2 提取器 vs 枚举（合成） | 4 | 论文核心主张的硅片证据 |
| 2 | §3 A1 两轴错峰 | 3 | GEMM n=128 的 role 数；撕裂缓解是否可用 |
| 3 | §3 A2 role 剖析 + §2 tile1 | 2 + 6 | 稠密模型 2× 偏差的两个因子分开（§33） |
| 4 | §2 方程 stencil | 10 | 三个 application 对 Tungsten |
| 5 | §2 stmt sddmm / spgemm + §2 其余 stmt | 2 + 4 | SDDMM / SpGEMM 首数；方言修复后的 stmt 对照 |
| 6 | §3 A3 颜色环 | 9 | ring 对 segments 的代价；mirror_band 穿透版 |
| 7 | §4 待生成：B2 真实矩阵、B3 规模点、f16 | 6 + 2 + 2 | 真实矩阵上的主张；摊薄曲线；同精度对 CereSpMM |
| 8 | 服务器侧基线 | — | hypersparse、CereSpMM、EPCC 对表 |
| 9 | §3 A5 role 2.5D | 2 | 先要 cslc 日志 |

每包跑两次，记两次之差作噪声；B2 的 4 个包跑三次。结果写 `experiments/batch3/results_hw.csv`（包名、cycles、计时窗、精度、矩阵、两次之差）。**请把 batch2 / batch2b 的 `results_hw.csv`、`role_mirror/results_fixed.csv`、`baselines/results/baselines_hw.csv` 同步到这边**，§33 的分解与 tile1 的常数都要用。

## 1. 有数的包（不需要重跑）

| 内核 | 包 | 周期 | 来源 |
|---|---|---|---|
| Cholesky n=64 展开 | `chol_generic_cyclic_8x8_64_tiles{,_taskproto,_materialised,_relay}` | 最优 68,444（taskproto） | batch2 |
| Cholesky n=128 展开 | `chol_generic_cyclic_8x8_128_tiles{,_taskproto,_materialised,_relay}` | 最优 200,746（taskproto） | batch2 |
| Cholesky n=64/128/256 role | `role_chol_8x8_{64,128,256}{,_v1}`（服务器补丁版与作者补丁版） | 78,048 / 230,814 / 813,996（作者补丁）；821,621（n=256 我方修复版） | batch2b |
| Cholesky 2.5D n=64 | `chol_25d_c4_mod_s02_binary_8x8_64_tiles` | 70,458（2D 对照 68,701） | batch2b A3 |
| Cholesky 2.5D n=128 relay | `chol_25d_c4_mod_s02_binary_8x8_128_tiles_relay` | 链接失败（.bss） | batch2 |
| Cholesky mirror_band n=128 | `chol_mirror_band_8x8_128_tiles`、`chol_25d_mirror_band_c4_s20_chain_8x8_128_tiles` | 链接失败（.text/.bss） | batch2b G10 |
| LU n=128 role | `role_lu_8x8_128{,_v1}` | 243,015 / 241,546 | batch2 / 2b |
| GEMM n=64 展开 | `gemm_generic_cyclic_8x8_64_tiles` | 25,173（两遍相同） | batch3 B4 |
| GEMM n=128 展开 | `gemm_generic_cyclic_8x8_128_tiles` | 链接失败（.bss） | batch3 |
| GEMM role | `role_gemm_{2x2_32,1x8_64,8x8_64,8x8_128}{,_v1}{,_barrier}` | 数值撕裂（1×8 纯行正确）；n=128 209,952 作废 | batch2 / 2b A2 |
| GEMV | `gemv_bine_8x8_64_f16{,_taskproto}` | 392（taskproto，D off） | batch2 |
| 线/点校准 | `line_gemm_1x8_n64{,_relay}`、`pingpong_chol_1x2_n16{,_taskproto}`、`role_chol_1x2_16{,_v1}` | 数在服务器账本（H/S/D 开关的净值来自这些） | batch2 |
| stencil5 | `stencil5_8x8_64_T10_tiles{,_taskproto,_materialised}` | D off 省 4.8%；数在服务器账本 | batch2 |
| stencil_col | `stencil_col_8x8_Z64_T10` | 10,564 | batch2b H |
| SpMV csr | `spmv_csr_8x8_512_d05_binary`、`spmv_csr_8x8_512_band3_binary` | 12,383 / 18,170 | batch2b E |
| SpMV dia | `spmv_dia_8x8_512_band3_binary` | 2,051 | batch2b E |
| SpMV plaw12 三变体 | `spmv_auto_8x8_512_plaw12_binary{,_nnz,_snake_nnz}` | 11,555 / 9,087 / 7,238 | batch2b E |
| SpMM | `spmm_csr_8x8_512_d05_N8_binary{,_xp2}`、`spmm_coo_8x8_512_d05_N8_chain_xp4`、`spmm_auto_8x8_512_mix_N8_binary` | 21,618 / 26,782 / xp4 与 mix 数在账本 | batch2b E |
| stmt SpMV（修复前，能跑） | `stmt_spmv_8x8_512_plaw12_binary_nnz{,_csr,_sell4}` | 9,087 / 8,901 / 14,332 | batch2b |
| HLRS 基线 | cerebras-spmv resident，plaw12 / d05 | 9,321 & 9,403 / 11,879 & 11,879 | batch3 B1 |

## 2. 修复后重新生成、需重跑

| 包 | 数量 | 修复 | 备注 |
|---|---|---|---|
| `heateq9pt_{4x6_t2_T30,4x6_t2_T30_strips,8x8_t8_T10,8x8_t8_T10_1d}`、`grayscott_{2x2_t4_T10,4x4_t2_T10,8x8_t8_T10}`、`swe_{2x2_t4_T50,8x8_t1_T50,8x8_t4_T10}` | 10 | DSR 16 上限（bug #8，DSD 池化） | 对 Tungsten 模拟器 7,724 / 15,816 / 24,522（总周期按步折算） |
| `stmt_sddmm_8x8_512_plaw12_K64`、`stmt_spgemm_8x8_512_plaw12_nnz` | 2 | hw 方言（bug #9） | 首个硅片数 |
| `stmt_spmv_8x8_512_plaw12_binary_nnz{,_csr,_sell4}`、`stmt_spmm_8x8_512_plaw12_N8_chain_xp2` | 4 | 同上 | 旧数在宽容编译下得到，重跑确认不变 |
| `tile1_{chol_1x1_n8,chol_1x1_n16,lu_1x1_n16}{,_materialised}` | 6 | layout.csl 的 `c0` 声明 | 单 PE 瓦片核常数；若 batch2b 已跑过请给数，不必重跑 |
| `role_chol_8x8_{64,128,256}{,_v1}`、`role_lu_8x8_128{,_v1}`、`role_chol_1x2_16{,_v1}`、`role_gemm_8x8_128{,_v1}` | 13 | `pre_waited` 死锁修复 | 服务器用同思路补丁已跑通；作者补丁版 9 个对照已在 batch2b。不再重跑 |

## 3. 已生成、排队未跑

| 组 | 包 | 数量 | 判决规则 |
|---|---|---|---|
| B1 同 N 对 CereSpMM（已生成 11-30） | `spmm_csr_8x8_512_{d05,plaw12}_N{16,32}_binary` + CereSpMM Nt=8/16/32 同矩阵 | 4 + 服务器 | 同 N、同矩阵下的周期比；N=32 的 store 4,727 词可能链接不过；f16 对 f32 仍要标 |
| d05 搜索点（已生成 11-30） | `spmv_auto_8x8_512_d05_binary_snake_nnz` vs `spmv_csr_8x8_512_d05_binary` 12,383 | 1 | 搜索是否追回 HLRS 的 4% |
| B2 提取器 vs 枚举 | `spmv_{extracted,enumerated}_8x8_512_{plaw6,plaw24}` | 4 | 提取器更快且差距 > 运行间噪声，方向与模型一致（模型 −10.4% / −7.7%） |
| A1 两轴错峰 | `role_gemm_{2x2_32,8x8_64,8x8_128}_stagger` | 3 | 三个都数值正确 → GEMM role 数进主表；2×2 仍错 → 触发条件不止两轴并发 |
| A2 role 剖析 | `role_chol_8x8_{64,128}_prof` | 2 | ops / protocol / idle 三桶的每 PE max/mean |
| A3 颜色环 | `chol_8x8_{64,128}_{ring,seg}`、`trsm_8x8_64_{ring,seg}`、`chol_generic_cyclic_8x8_128_tiles_ring`、`chol_mirror_band_8x8_128_tiles{,_ring}` | 9 | ring − seg = ADV + 整线 drain − 换绑；mirror_band 可能链接 OOM |
| A5 role 2.5D | `role_chol25d_c4_s02_8x8_{64,128}` | 2 | 先要 cslc 报错原文 |

## 4. 待生成

| 组 | 包 | 数量 | 前提 |
|---|---|---|---|
| B2 真实矩阵 | `spmv_{extracted,enumerated}_8x8_<mtx>` × 3 | 6 | 服务器放 3 个 SuiteSparse .mtx（512–2048 行，行度不均；候选 west0497、gre_512、bcsstk04/05、dwt_512）到 `experiments/batch3/matrices/` |
| B3 规模点 | `role_chol_8x8_512`、`role_lu_8x8_256` | 2 | 镜像检查约 1 小时 |
| B1 f16 | `spmm_csr_8x8_512_{d05,plaw12}_N{8,16}_f16` | 4 | 稀疏瓦片核的 f16 存储与内核**未做**（瓦片核的 store 是 f32 数组；约一天），做完才能与 CereSpMM 同精度 |
| B5 可选 | `spmv_auto_<mtx>` vs `spmv_csr_<mtx>` | 按 B2 矩阵 | 格式混合在真实矩阵上的收益 |

## 5. 服务器侧基线

| 基线 | 对照我方包 | 状态 |
|---|---|---|
| 官方 spmv-hypersparse（f32） | `spmv_csr_8x8_512_d05_binary` 12,383 | 阻塞：5 处补丁后 runtime create 502（§34） |
| CereSpMM csr_fp16 SpMM | `spmm_csr_8x8_512_d05_N8_binary` 21,618（f32，标明精度） | 有数：~104,416（N=8，跨精度，参考）；同 N=32 对照待做 |
| EPCC wse-stencil | `stencil_col_8x8_Z64_T10` 10,564 | 待对表 |
| 官方 Cholesky / GEMM / GEMV、WaferLLM | 已有（见 §1） | 完成 |

## 6. 汇总

| 状态 | 包数 |
|---|---|
| 有数 | 约 70（batch2 38 + batch2b 49 中成功的 + batch3 2） |
| 重跑 | 22（其中 13 个 role 不再重跑，实际 9 + tile1 6 视情况） |
| 排队 | 20 |
| 待生成 | 10（+ B5） |
