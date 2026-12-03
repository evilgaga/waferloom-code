# batch 2 上机清单（2026-11-26）

每个包：`cd experiments/batch2/hw/<pkg> && bash build.sh`，把 `run.py` 打印的两行（`max abs error …`、`cycles: max … min … | model: …`）填进 `results_hw.csv`。
编译失败的包把 cslc 的第一条 error 原文贴进 `status` 列——这比跑通的结果更有用。

顺序按"一个包决定一个未知数"排，前 8 个出来就能定载体下一版怎么改；后面的可以等队列空再跑。

| # | 包 | 回答的问题 | 对照数（来源） |
|---|---|---|---|
| 1 | `role_chol_1x2_16` | 角色程序 CSL 能不能编、协议能不能跑 | 展开版 `pingpong_chol_1x2_n16` |
| 2 | `tile1_chol_1x1_n8` / `_materialised` | H：块核 DSD 外提收回多少 | tilegen_check v1 CS-3 单 PE 3,606；模型 1,542 |
| 3 | `pingpong_chol_1x2_n16` / `_taskproto` | D：段协议每段省多少 | — |
| 4 | `line_gemm_1x8_n64` / `_relay` | S：穿透路由 vs 存储转发每跳 | — |
| 5 | `chol_generic_cyclic_8x8_64_tiles`（+ `_taskproto` `_materialised` `_relay`） | 整体 n=64 | batch 1 v2 CS-3 70,889；官方 32,613 |
| 6 | `role_chol_8x8_64` / `_v1` | 角色程序 vs 展开版，预取的作用 | 同上 |
| 7 | `gemv_bine_8x8_64_f16` / `_taskproto` | GEMV 最快树上的协议 D | batch 1 v2 392；WaferLLM 238.6；min-PE 205 |
| 8 | `chol_generic_cyclic_8x8_128_tiles`（4 种） | 整体 n=128 | batch 1 v2 segments 206,769；官方 173,449 |
| 9 | `role_chol_8x8_128` / `_v1`、`role_lu_8x8_128` / `_v1`、`role_gemm_8x8_128` / `_v1` | 角色程序 n=128 | 第 8 项 |
| 10 | `role_chol_8x8_256` | 展开版做不到的规模 | 官方 n=256（需要你跑一次官方包） |
| 11 | `tile1_chol_1x1_n16`、`tile1_lu_1x1_n16`（± `_materialised`） | H 在 b=16 和 LU 上 | — |
| 12 | `stencil5_8x8_64_T10_tiles`（+ `_taskproto` `_materialised`） | stencil 上的 H、D | batch 1 v2 12,478；手写 11,173 |
| 14 | `role_chol25d_c4_s02_8x8_64`、`role_chol25d_c4_s02_8x8_128` | 2.5D 的参数化版本：代码量与 n 无关的 2.5D | 第 13 项的展开版、第 6/9 项的 2D 角色版 |
| 13 | `chol_25d_c4_mod_s02_binary_8x8_64_tiles`、`chol_25d_c4_mod_s02_binary_8x8_128_tiles_relay` | **搜索器从方程找出的 2.5D + 归约树**是否在硅片上赢 2D | 第 5/8 项的 2D 包；模型 calib2 n=64 30,533 vs 34,905，n=128 92,931 vs 108,722（lean 常数在 n=64 上方向相反：36,858 vs 36,473，所以这是真正要靠硅片裁决的一项） |

`results_hw.csv` 的列：`package,max_abs_error,cycles_max,cycles_min,model,status`（和 batch 1 一样；`model` 直接抄 run.py 打印的 model 值）。

第 1 项如果编译失败，把错误发我，角色程序的 CSL 只有四处是新写法（`while (true)`、`prefetched == false`、`post_recv/post_send` 的 switch 选微线程号、`desc[...]` 的 i16 下标运算），都能当场改。

## 追加（提交之后，2026-11-26 晚）：batch 2b，可等队列空再跑

| # | 包 | 回答的问题 | 对照数（来源） |
|---|---|---|---|
| 15 | `chol_mirror_band_8x8_128_tiles`、`chol_25d_mirror_band_c4_s20_chain_8x8_128_tiles` | 对称折叠布局（`--place mirror_band`：(i//8 + j//8) 为奇数的 8×8 块片放到转置坐标 (j%8, i%8)，n=128 时 64/64 个 PE 都有块，cyclic 只有 36/64 在 n=64、64/64 但负载 0.39 在 n=128）在硅片上是否赢 cyclic | 模型 calib2（`layering.py --place cyclic,mirror_band`，n=128）：2D mirror_band 99,948 vs cyclic 108,722；2.5D c=4 chain shift(2,0) mirror_band 88,908 vs cyclic 最好 97,757。**注意**：这两个包的 segments 下沉都因为静态色超预算（需要 >22 色，cyclic 只要 17）退化成了 relay（存储转发），而 batch 1 v2 里 relay 是慢的那种下沉；所以硅片数要和第 8 项的 `_relay` 包比才公平，和 segments 包比不公平。彻底解决要做色的分时复用（switch 位置），即待办第 9 项。 |
| 16 | `stencil_col_8x8_Z64_T10` | stencil 的第二种映射：每个 PE 一个 (x,y) 点、z 方向 64 个 f32 成向量，3D 6 邻 Jacobi（`wc.py gen stencil --mapping column --Z 64 --T 10`，`tilegen.k_stencil_col`，四个邻居列作为 fabric 流直接进 DSD 运算）；每次迭代每 PE 发 4×64 词、算 7 条向量语句 | 对照 EPCC wse-stencil 的 `loop-kernel`（同映射、同方程）：在它的仓库里 `xdim=8 ydim=8 zdim=66 iter_count=10 ./driver.sh loop-kernel-small --target=3 -f`（zdim 含 2 的 halo，所以 66 → 内部 64）；指令级执行器 vs numpy 0.00e+00；模型（tilegen 块核）每 PE 每迭代 191.6 周期的计算 |
| 17 | `spmv_csr_8x8_512_d05_binary`、`spmm_csr_8x8_512_d05_N8_binary` | 第一批稀疏包：每 PE 一个 64×64 的 CSR 瓦片（存储里打包成 f32：[nrows, nnz, rowptr, col, val]），x 段沿列组播，部分和沿行二叉树归约；SpMV 核是标量逐非零 fma（`spmv_csr`），SpMM 核是每个非零一条长度 N 的 `@fmacs`（`spmm_csr`）。n=512，元素密度 5%（nnz 13,478，最大瓦片 282），指令级执行器 vs A@X 1.9e-06 / 3.8e-06 | 常数待定：模型按每非零 7 周期（标量）/ 6+N（向量）估，calib2 2,620 / 6,834；对照 `baselines/community/cerebras-spmv`（HLRS）和官方 `spmv-hypersparse`，先用这两个包把每非零的真实周期拟出来 |
| 18 | `spmv_dia_8x8_512_band3_binary` vs `spmv_csr_8x8_512_band3_binary`；`spmm_auto_8x8_512_mix_N8_binary` | **瓦片格式**这一维（CereSpMM 的 BCSR/BCOO/BDIA 变成我们块核层的搜索点 csr/coo/ell/dia，`--format auto` 每个瓦片各选模型最便宜的）：元素带宽 3 的 512² 矩阵（nnz 3,572，22 个非零瓦片），dia 核是每条对角线两条向量语句（`@fmuls` 进 scratch + `@fadds`），csr 核是逐非零标量；混合矩阵（密度 3% + 带 3）N=8，auto 选出 csr 8 / coo 56 | 模型 calib2：dia 1,328 vs csr 3,684（2.8×，这是 CereSpMM 论文里 BDIA 赢带状矩阵的同一机制）；混合 10,693。三个包都过执行器和 lint；常数全部待拟（SPMV_CYC_PER_NZ 7、COO 8、DIA_SETUP 8、DIA_VEC 2） |
| 19 | `heateq9pt_4x6_t2_T30`（+ `_strips` A/B：条带形式）、`heateq9pt_8x8_t8_T10`（+ `_1d` A/B：1-D 向量化）、`grayscott_2x2_t4_T10`、`grayscott_8x8_t8_T10`、`swe_8x8_t1_T50`、`swe_2x2_t4_T50`、`swe_8x8_t4_T10` | **方程驱动的 stencil**（`stencil_eq.py`）：应用只写字段、半径、边界、两步循环体的各相位（交换哪些场 + 一个 tilegen 更新核），DAG/映射/下沉/发射全是通用路径。三个 Tungsten Aviary 应用按它们 test.rc 的配置：heateq9pt t1（4×6 PE、N=2、30 步、周期边界）、gray-scott t1（2×2 PE、4×4 格、10 步、反射边界、钳位）、swe n8（8×8 PE、NC=1、50 步）和 n8-nc4（2×2、NC=4）；外加 8×8 PE × 8×8/4×4 格的放大版 | Tungsten 模拟器总周期：heateq9pt 7,724 / 25,841，gray-scott 15,816，swe n8 24,522（模拟器自带计时口径）。我们 calib2 每时间步：heateq 4×6 739、8×8 2,421；gray-scott 2×2 见 stencil_eq.json、8×8 12,752；swe 8×8 NC=1 1,516、2×2 NC=4 2,711、8×8 NC=4 2,751。比的时候用每时间步稳态数 |
| 20 | `spmm_csr_8x8_512_d05_N8_binary_xp2`、`spmm_coo_8x8_512_d05_N8_chain_xp4`（对照 17 的 `spmm_csr_8x8_512_d05_N8_binary`） | **x 流水线**这一维（`--xp`，官方 spmv-hypersparse 的“列车”：x_j 切成 xp 段分别向下整列多播，A_ij 存成 xp 个列条 A/A1/A2/A3，第 s 段一落地就算 P_ij += A^s_ij x^s_j，后面的段还在路上）。随机 5%、512²、N=8 | 两个模型对这一维意见不一致：calib2（`search spmv`）csr binary xp1→xp2 6,834→6,307，coo chain xp1→xp4 6,916→5,707；gen 时的 segments 模型 csr binary xp1→xp2 9,156→9,318（略差）。**硬件数决定哪个模型对**。两包过执行器（2.9e-06 / 3.8e-06）和 lint；N=1 时模型说 xp 不划算（每条列条多一份行指针/对角线开销），搜索自己选 xp=1 |
| 21 | `spmv_auto_8x8_512_plaw12_binary_snake_nnz` vs `spmv_auto_8x8_512_plaw12_binary` | **重排 + 分块边界**两维（`--reorder nnzsnake`：按行/列 nnz 排序后蛇形发给 8 个块，`--split nnz`：按 nnz 累计等分切块边界，块大小不等；官方 README 建议的 `analyze.cpp` 负载均衡和 HLRS 的行条带等分变成搜索点）。幂律行度矩阵 `plaw:12`（nnz 6,367，行 nnz 的 CV 2.46），N=1 | calib2（`search spmv`）2,101 → 1,662（−21%），瓦片 nnz 均衡度 0.45 → 0.77，行块边界 [0,38,94,137,224,283,356,433,512]；两包过执行器（1.1e-06 / 1.4e-06）和 lint。包里 `perm_rows.npy`/`perm_cols.npy` 记录置换，y 回映射 (A x)[p] 在 host 端 |
| 22 | `stmt_spmv_8x8_512_plaw12_binary_nnz` vs `spmv_auto_8x8_512_plaw12_binary_nnz`（A/B：同一调度，生成内核 vs 手写内核）；`stmt_spmm_8x8_512_plaw12_N8_chain_xp2`；`stmt_sddmm_8x8_512_plaw12_K64`；`stmt_spgemm_8x8_512_plaw12_nnz` | **生成的瓦片内核**（`kernelgen.Spec`：一条语句 + 每个 operand 的格式 → CSL 函数 + 打包存储上的 numpy 语义 + 代价公式，三者同一循环结构；`tensor_stmt.py gen`）。SpMV 的 A/B 两包模型值相同（1,004 relay / 968 flood），只有内核文本不同——硬件上应当周期相同，不同就是生成器的问题。SDDMM（输出按模式 S 的非零顺序存值，掩码 operand）和块级 SpGEMM（A、B 都 csr，二级稀疏循环）是**第一次有包**的两条语句 | 四包过执行器（3.8e-06 / 1.5e-05 / 7.6e-06 / 5.7e-06）和 lint。SDDMM 的点积是标量循环（K=64 每个非零 64 次标量 fma），SpGEMM 全标量——这是生成器 v1 的诚实形态，向量化是下一步；gen 时模型 SDDMM 786,516、SpGEMM 272,670（占位常数，只看硬件） |
| 23 | `stmt_spmv_8x8_512_plaw12_binary_nnz_sell4`、`stmt_spmv_8x8_512_plaw12_binary_nnz_csr`（与 22 的 `..._nnz`（coo）同一调度，三种 driver 格式的生成内核） | **E 步：格式作为提交物**。`agent/formats/sell.py` 是按 `agent/prompts/format_api.md` 的契约写的 SELL-C（C=4，σ=1）driver 格式：只写 pack / csl_header / csl_loop / py_iter，SpMV/SpMM/SDDMM/SpGEMM 的内核由 kernelgen 派生；`agent/format_harness.py` 六个阶段全过（往返、四条语句、CSL 文本、4×4 包执行器 1.9e-06、lint、代价表）。模型（calib2）coo 1,706 / csr 1,911 / sell4 12,986——sell4 的 stored 估计（半个 ELL 填充）在幂律瓦片上很差，这是提交者自己写的代价模型，硬件会说它对不对 | 三包过执行器（均 3.8e-06）和 lint；gen 时模型三者都是 1,004/968（它按 flops 算，分不出内核差别）。硬件上三者的差 = 三种内核的真实每非零代价，也是 SPMV_CYC_PER_NZ / COO / 填充常数的校准数据 |
| 24 | `role_chol_8x8_64_prof`、`role_chol_8x8_128_prof`（`--role-profile`） | **role 常数开销 +15% 的分解**：tsc 分三桶——ops（tile 核）、protocol（desc 解析 / 收发投递 / 任务切换）、idle（等待）；run.py 打印每 PE 的 max/mean。同时所有 role 包的 `slot_off` 加了 1 项缓存（同级 ops 多次查同一外来块）——对照 §24 表里的 78,929 / 232,377 看缓存省了多少，profile 行看剩下的在哪 | 待跑。注意 `tsc` 数组从 3 词扩到 5 词，所有 role 包的 run.py 同步改了 |
| 25 | `chol_8x8_64_ring`/`_seg`、`chol_8x8_128_ring`/`_seg`、`trsm_8x8_64_ring`/`_seg`（interp 载体）；`chol_generic_cyclic_8x8_128_tiles_ring`（对照已有 `chol_generic_cyclic_8x8_128_tiles`）；`chol_mirror_band_8x8_128_tiles_ring` vs `chol_mirror_band_8x8_128_tiles`（relay 退化版） | **颜色环降低**（README §27）：整线泛洪 + 4 位置环复用颜色，chol 3 色 / trsm 4 色 / mirror_band 12 色（segments 要 9–17 色，mirror_band 超 21 色退化成 relay）。同一载体的 ring vs seg 差 = ADV 与整线 drain 的代价减去换绑的代价；mirror_band 第一次有穿透版硅片数 | 模型（gen dag）cyclic n=128：ring 106,797 vs segments 112,847；mirror_band：ring 98,655 vs relay 99,843。8 个包都过执行器与 lint；ADV/drain 常数未进模型 |
| 26 | `role_gemm_2x2_32_stagger`、`role_gemm_8x8_64_stagger`、`role_gemm_8x8_128_stagger`（对照同名无后缀包与 `_barrier`） | **两轴接收错峰**（README §28，`--stagger-axes`）：batch2b 判决撕裂只在行、列同时接收时出现；错峰后每个子步只有一个轴（gemm 8×8：392/512 个混轴子步 → 0，子步数 8 → 16/PE）。三个都对 → 缓解可用；2×2 仍错 → 触发条件另有其它 | 镜像 0.0 / 0 race、lint OK；模型未改（每级多一次 wait） |
