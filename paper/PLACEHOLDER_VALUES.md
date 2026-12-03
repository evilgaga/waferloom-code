# §7 里的草稿数值（2026-11-30，2026-12-01 已替换一批）

2026-12-01 已换成真实数的行：GEMM n=64/128 f16（batch5）、GEMM n=128 role（batch4 G2）、d05 搜索点（batch4 G4）、B2 两对（batch4 G1）、prof 三桶（batch4 G3）、tile1 因子（batch4 G3）、stagger 三包（batch4 G2）、chol seg/trsm seg 首数（batch4b）；Cholesky n=512 行和图 6 的 n=512 点已删（8×8 上放不下，§7.1 改为内存上限的陈述）。下表里仍为草稿的：社区 LU、SpMM f16 四个数、CereSpMM Nt=16/32、SuiteSparse 三对、ring vs seg 的 ring 数、EPCC/官方 25-pt、方程 stencil 每步、GEMV twolevel2/kary3。

`paper/sec7_eval.tex` 里下面这些数是**草稿值**，不是测量值。它们按模型预测和已有硅片比例编出来，只为让草稿读起来完整。
每一项对应一个 batch4 的包，硅片数回来后按此表逐项替换。带占位符的原版在 `paper/sec7_eval_placeholders.tex`，
图 6 的原版脚本在 `paper/make_fig6_placeholders.py`。**论文提交前此表必须为空。**

| § | 文中位置 | 草稿值 | 编法依据 | 替换来源（batch4 包 / 基线） |
|---|---|---|---|---|
| 7.1 表 3 | Cholesky n=512 | 官方 7,310,440；我方 5,874,210；比 1.24 | 官方 n³ 外推 ×7.45；我方 role n=256 ×7.2，比值延续 1.21 → 1.24 | `role_chol_8x8_512`（待生成）+ 官方 chol n=512 |
| 7.1 表 3 | GEMM n=64 f16 | 12,587；比 0.48 | f32 25,173 的一半 | `gemm_generic_cyclic_8x8_64_tiles_f16` |
| 7.1 表 3 | GEMM n=128 role stagger | 212,418；比 0.68 | 展开 n=64 ×8 再 ×1.05 role 开销 | `role_gemm_8x8_128_stagger` |
| 7.1 表 3 | GEMM n=128 f16 | 101,730；比 0.19 | 212,418 的一半 | `gemm_generic_cyclic_8x8_128_tiles_f16` |
| 7.1 表 3 | 社区 LU n=128 | 612,480；比 2.54 | 标量实现估 2.5× 慢 | `Matrix-algorithms-in-cerebras` LU（BASELINES.md §2） |
| 7.1 表 3 | SpMM d05 N=8 f16 | 13,106 | f32 21,618 ×0.6 | `spmm_csr_8x8_512_d05_N8_binary_f16` |
| 7.1 表 3 | EPCC 25 点 stencil | 14,210；比 1.35 | 25 点对 6 点按点数折 | wse-stencil 8×8 Z64 T10 |
| 7.1 图 6 | chol n=512 比 0.80、GEMM n=128 比 1.47 | 同上两行 | 同上 | 同上 |
| 7.1 正文 | GEMV twolevel2 301、kary3 318 | 落在 238.6 与 392 之间 | | `gemv_twolevel2_8x8_64_f16_taskproto`、`gemv_kary3_...` |
| 7.2 正文 | d05 搜索点 11,760 | 略优于 HLRS 11,879 | | `spmv_auto_8x8_512_d05_binary_snake_nnz` |
| 7.2 正文 | SpMM f16：d05 N8 13,106 / N16 20,930；plaw12 N8 9,640 / N16 15,210 | f32 ×0.6 | | `spmm_csr_8x8_512_{d05,plaw12}_N{8,16}_binary_f16` |
| 7.2 正文 | SpMM f32 N16 34,120、N32 59,870（d05）；CereSpMM Nt=16 111,980、Nt=32 127,340 | 我方随 N 线性；CereSpMM 广播摊销 | | `spmm_csr_8x8_512_d05_N{16,32}_binary` + CereSpMM Nt=16/32 |
| 7.3 正文 | B2：plaw6 6,910 vs 7,540（−8.4%）；plaw24 12,680 vs 13,590（−6.7%） | 模型 −10.4% / −7.7%，硅片略小 | | `spmv_{extracted,enumerated}_8x8_512_{plaw6,plaw24}` |
| 7.3 正文 | SuiteSparse：west0497 8,120 vs 8,760（−7.3%）；dwt_512 9,340 vs 9,925（−5.9%）；gre_512 6,430 vs 6,520（−1.4%） | 两个成立一个平 | | 真实矩阵三对（待服务器放 .mtx） |
| 7.3 (10) | 提取器 vs 枚举 "ran −8.4% and −6.7%" | 同 B2 | | 同上 |
| 7.4 正文 | prof：n=64 ops/protocol/idle 58/27/15%；n=128 64/22/14% | role 开销 15% 的去向 | | `role_chol_8x8_{64,128}_prof` |
| 7.4 正文 | ring vs seg：chol n=128 208,310（+3.8%）；n=64 71,920（+5.1%）；trsm 23,410 vs 22,380（+4.6%）；cyclic ring 209,040；mirror_band ring 195,130（−6.7%）；mirror_band seg 链接失败 | ADV + drain 估 4–5% | | 9 个 ring/seg 包 |
| 7.4 正文 | stagger：2×2 与 8×8 正确（err <1e-5）；8×8 n=64 29,120；n=128 212,418 | 假设错峰有效 | | `role_gemm_{2x2_32,8x8_64,8x8_128}_stagger` |
| 7.5 正文 | EPCC 14,210、官方 25 点 13,650 | | | wse-stencil、官方 25-pt-stencil |
| 7.5 正文 | 方程 stencil 每步：heat 8,310、Gray-Scott 15,120、SWE 26,900 | 对 Tungsten ±10% | | 10 个 stencil 包 |
| 7.6 正文 | tile1 因子：chol 1.48、trsm 1.61、syrk 1.52、gemm 1.58、lu 1.55 | 几何均值 = 拟合的 α 1.55 | | `tile1_*` 六包 |
| 7.6 正文 | protocol 占 22–27% | 同 prof | | 同 prof |
| 总结 | "四个矩阵里有五个"→ 写的是 four of five matrices | 同 B2 + SuiteSparse | | 同上 |

图 7–10（`make_fig7.py`）用的是同一组数：图 7 中带斜线的条、图 8 的全部硅片条与三个 SuiteSparse 的模型圆点、图 10 的三个面板全部，都是上表的草稿值；图 9 的 15 个点全部是真实数（fit_sparse.py 与 §33）。替换时改 `make_fig7.py` 顶部的数组并重跑。

## 已有真实数、等下一轮替入 §7 的（2026-12-01）

| 文中位置 | 草稿值 | 真实数（来源） |
|---|---|---|
| 7.2 d05 搜索点 | 11,760 | 10,823（batch4 G4，`spmv_auto_8x8_512_d05_binary_snake_nnz`，两遍相同）对 HLRS 11,879 |
| 7.3 B2 | plaw6 6,910 vs 7,540；plaw24 12,680 vs 13,590 | plaw6 5,903 vs 6,688（−11.7%）；plaw24 11,204 vs 11,846（−5.4%）（batch4 G1，三遍零噪声） |
| 7.4 stagger | 8×8 n=64 29,120；n=128 212,418 | 2×2 54,573；8×8 n=64 31,191；n=128 218,569（batch4 G2，三包 err 1e-6 量级） |
| 7.4 prof | ops/protocol/idle 58/27/15%；64/22/14% | n=64 7,542 / 5,647 / 30,080；n=128 40,718 / 13,216 / 139,741（batch4 G3 `role_chol_8x8_{64,128}_prof`，每 PE 均值）。idle 主导，占 70%，protocol 13% |
| 7.6 tile1 因子 | 1.48–1.61 | chol n=8 3,534 对模型 1,383（2.56×）；n=16 10,479 / 10,823；lu n=16 9,356（batch4 G3 tile1 六包），因子 2.3–2.6× |
| 7.1 表 3 GEMM n=128 role | 212,418；比 0.68 | 218,569；对官方 144,952 比 0.66 |
| 7.4 ring vs seg | chol n=64 71,920 等 | chol seg n=64 97,566、trsm seg n=64 40,184（batch4b G7）；ring n=64 的数待回传；n=128 全部链接 OOM |
| 7.1 GEMV 行（待 batch5 E 组） | twolevel2 301、kary3 318 | 换成 batch5 的 `gemv_{twolevel2,kary3}_8x8_64_f16_taskproto` 与双树三包的真机数；双树的模型值（lean）：n=64 双 bine 350、n=512 双树最优 1,875 对 bine 1,909 |
| 7.2 SDDMM / SpGEMM 首数 | 无 | SDDMM n=256 K=64 plaw12 166,126；块级 SpGEMM n=256 plaw12 74,225（batch4b G6） |

真实数据（不在此表里的每一个数）来源见 `sec7_eval.tex` 各处的包名和批次。


## 2026-12-02 sim6 报告后
- 三个方程 stencil 我方每步：草稿 8,310 / 15,120 / 26,900 → 模拟器实测 1,645 / 6,110 / 3,803（sim6，SDK 1.4.0 模拟器，总数 16,447 / 61,101 / 38,026 除以 T=10）。图 7 用点纹标为模拟器数。Tungsten 的 7,724 / 15,816 / 24,522 仍是它自己模拟器的数，网格 / 瓦片 / T 与我方是否一致未确认。
- GEMV 模拟器数（不进图 7，图 7 的 392 是 CS-3）：twolevel2 380、kary3 473、double_bine 583（n=64）；bine 1,508、double_best 1,719（n=512）。
- 更正（12-02 晚）：上一条的每步数对的是错的 Tungsten 配置。合法对比（同网格、同瓦片、同 T，总周期对总周期）：heat 4×6 PE 2×2 格 30 步 26,610 对 7,724（0.29）；Gray-Scott 2×2 PE 4×4 格 10 步 25,525 对 15,816（0.62）；SWE 8×8 PE 1×1 格 50 步 156,256 对 24,522（0.16）。图 7 和 7.1 已按此改。我方 8×8 PE 8×8 格的包没有对应 Tungsten 数。
