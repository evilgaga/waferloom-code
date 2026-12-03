# batch 5：服务器侧全部待跑项（2026-12-01）

这是综合报告（2026-12-01）之后服务器侧还需要跑的**全部**东西，一个目录。三部分：§1 我方包（本目录 `hw/`），§2 基线代码（服务器上已有的仓库，改参数重跑），§3 要回传的编译器输出。
口径不变：CS-3，8×8 PE，片上 tsc 窗，每包跑两遍。

```
cd experiments/batch5
REP=1 bash run_all.sh ; REP=2 bash run_all.sh
```

## 0. 进度（2026-12-01 rev2）

rev1 跑了 14/23：A 组 10 包和 B 组 2 包全部 SS≤16 编译失败（根因见 §1 A 行），C 组 GEMM f16 两包过（n=64 17,271，n=128 134,586；相对误差 5.3e-4 / 2.0e-4）。
rev2 重生成了 A、B 两组（12 包，加 2 个 `_1d` A/B 包），其余未跑的包（C 组剩 8、D 组 1、E 组 3）文件不变，接着跑即可。
rev3（同日晚）：E 组三包重生成——原包标题是 taskproto，代码却是 D 协议（直接调 `gen_gemv_tree.build` 绕过了 `wc.py` 设协议的那行），现在是 batch2 量过的 task 协议；文件已替换，`sim6/` 里是同一份。
rev1 失败的 12 个包冻结在 `failed_ss16/`，是 lint L9 的校准集（regress 阶段 "lint predicts SS<=16 failures x12"）。

## 1. 我方包（`packages_hw.txt` 顺序）

| 组 | 包 | 改了什么 / 为什么 | 回答的问题 |
|---|---|---|---|
| A 方程 stencil ×12 | `heateq9pt_*`、`grayscott_*`、`swe_*`（10 个配置 + `grayscott_8x8_t8_T10_1d`、`swe_8x8_t4_T10_1d`） | rev1 的 SS≤16 根因（服务器侧定位）：mem4d DSD 每个约占 4 个 DSR，计算核一条 `@fmacs` 里 3~4 个 mem4d，halo 段里 4 个并发 4-D 视图。rev2 三处改：(1) `tilegen` 的 2-D 形式成为预算下的选择（`TILE_DSR_BUDGET=14`，mem4d 记 4、mem1d 记 1，超预算的语句退回 1-D 行循环；三操作数语句拆成两条两操作数的；dst==src 重复占槽的 bug 修掉），每个核 ≤ 3 个 mem4d 对象；(2) 一行或一列的 halo 视图改为 mem1d（`emit_interp.VIEW_1D`），只有真正的矩形才用 mem4d，且在飞的矩形视图 ≤ 2（`MAX_VIEW4D_INFLIGHT`）；(3) lint L9 重写（按 DSD 种类计 DSR、在飞传输按段累计、mem4d 对象 ≤ 3），12 个失败包全部被标出，batch2/3/4 能链接的包无一误报。`_1d` 包是全 mem1d 的 A/B，若 3 个 mem4d 仍失败它们给出数 | 三个 application 对 Tungsten 的每步周期（§7.5）；2-D 对 1-D 的每步差（§7.6）。若仍 SS≤16，请回传 cslc 报错的文件、函数、行号 |
| B role 2.5D ×2 | `role_chol25d_c4_s02_8x8_{64,128}` | rev1 失败点是 `tile_add`，4 个 mem4d 对象（dst==src 重复占槽）；rev2 为 3 个 | 2.5D 的真机判决（§7.3） |
| C 同精度 f16 ×10 | `gemm_generic_cyclic_8x8_{64,128}_tiles_f16`、`spmm_csr_8x8_512_{d05,plaw12}_N{8,16,32}_binary_f16`、`gemv_{twolevel2,kary3}_8x8_64_f16_taskproto` | batch4 G4b/G4c 的包，报告里没有数。判错用**相对误差 ≤ 1e-2**（expected_store 是 f32） | GEMM 对 WaferLLM f16 6,044 / 19,032；SpMM 对 CereSpMM f16；GEMV 的树与载体差距分离（§7.1） |
| D 规模点 ×1 | `role_lu_8x8_256`（lint W10 37 KB，预计能链接） | 新生成，含拆分内核，内核比 batch2 的 role 程序多了几次函数调用（每次约数十周期，对 n=256 的 ~1e6 周期可忽略） | LU n=256 对社区 LU（§7.1 图 6 的摊薄曲线） |
| E GEMV 树 ×3 | `gemv_double_bine_8x8_64_f16_taskproto`、`gemv_bine_8x8_512_f16_taskproto`、`gemv_double_best_8x8_512_f16_taskproto`（树在 `hw/gemv_trees_batch5.json`） | 归约树搜索改成通用驱动（`compiler/reduce_tree_search.py`，GEMV/SpMV 共用），恒等式 R13（归约对输出切分可交换）进 `reduce_egraph.py`，`reduce_tree.SplitTree`（k 段各自一棵树同时跑）。双树 = MeshGEMV 的结构。这组还验证了一个发射器修复：同一步同一色上两条流（落地 + addfwd）原来按种类顺序消费，收错载荷，现在按发送方顺序（`PEStep.rx_order`），regress 28/28 | §7.1 GEMV 行：搜索空间含 MeshGEMV 的结构之后，n=64 单树对双树、n=512 单树（bine）对双树（搜索最优）的真机数；WaferLLM n=512 是 1,752.3（col1 重跑） |
| D' 不跑 | `role_chol_8x8_512`（在 `hw/` 里，不在 `packages_hw.txt`） | lint L10：每 PE 70 KB（store 11,776 词 = 46 KB，desc 8 KB，代码 16 KB）。role 载体的驻留面板缓冲随 nb 增长，n=512 在 8×8 上放不下，要先做缓冲复用。这是 §7.1 的一句真话：role 载体的规模上限由每 PE 内存定，n=256 是 8×8 的最后一个点，n=512 要 16×16 | 官方 Cholesky n=512 这次不用跑 |

batch4b 里仍链接 OOM 的包（`chol_8x8_128_{ring,seg}`、`chol_generic_cyclic_8x8_128_tiles_ring`、`chol_mirror_band_8x8_128_tiles{,_ring}`、`stmt_sddmm_8x8_512_plaw12_K64`）这次不重跑，等 §3 的链接器 size 输出再改。

## 2. 基线（服务器上已有，改参数）

| 基线 | 跑什么 | 对应我方 |
|---|---|---|
| CereSpMM `csr_fp16`（`baselines/community/CereSpMM/`，构建命令见 `batch4/BASELINES.md` §1） | d05 矩阵 Nt=16、Nt=32；plaw12 矩阵 Nt=8、16、32（矩阵文件用我方包 `initial_store.json` 对应的 .mtx，`experiments/batch4/BASELINES.md` 写了导出法） | C 组 SpMM f16 六包 |
| 社区 LU（`Matrix-algorithms-in-cerebras`，`batch4/BASELINES.md` §2） | n=128、n=256，8×8 | `role_lu_8x8_128_v1`（241,546，batch2b）、D 组 `role_lu_8x8_256` |
| 官方 25-pt stencil（csl-examples）8×8，Z=64，T=10 | 单次迭代计时同我方 | `stencil_col_8x8_Z64_T10`（10,564，batch2b） |
| EPCC wse-stencil 8×8 Z=64 T=10 | 同上 | 同上 |
| Tungsten 三个方程 stencil 每步周期 | 已有 7,724 / 15,816 / 24,522，确认网格、瓦片、T 与我方 A 组 8×8 配置一致，不一致则按我方配置重跑 | A 组 |

## 3. 要回传的编译器输出

另一个问题：batch2 的 `role_chol_8x8_256`、`role_lu_8x8_128_v1`、`role_gemm_1x8_64` 的 pe.csl 都含 `-%` / `+%`，却在 CS-3 上链接运行了；G8 报的 `-%` 词法错误是不是另一个 cslc 版本（appliance 更新过）？请回一句。


1. 任何仍 SS≤16 的包：cslc 完整报错（文件、函数、行号）。L9 lint 要用它校准。
2. 任何链接 OOM 的包：链接器的 size / map 输出（`.text`、`.bss`、`.data` 各多少字节，哪个段超）。`chol_8x8_128_seg` 的数据只有 4.7 KB + 213 行代码却 OOM，资源 lint 解释不了。
3. batch4b G7 的 `chol_8x8_64_ring` 的数（报告只给了 seg 97,566 和 trsm seg 40,184）。若 ring 也链接失败，归到第 2 条。

结果写 `results_v1/results_hw_rep{1,2}.csv`；基线写 `baselines/results/baselines_hw.csv`（code、matrix、n 或 Nt、cycles、window）。
