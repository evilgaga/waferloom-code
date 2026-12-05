# 实验矩阵（Experiment matrix）

维护规则：每跑一个真机/模拟器点，就在对应行的"已测"列加一条，格式固定为
`<数值> (<机器>, <网格>, <尺寸>, <精度>, <怎么测的>, <日期>)`，不要写缩写。模型数字必须标注"模型"。
最后更新：2026-11-24（晚：载体改为计算/通信重叠，batch 1 全部重新生成，见第 5 节）

## 1. 内核 × baseline × 状态

| 内核 | 类 | 已有 baseline 代码（来源） | 我们的路径 | 已测 | 待测 |
|---|---|---|---|---|---|
| GEMM | A 稠密块代数 | WaferLLM MeshGEMM（OSDI'25 开源，f16）；Tungsten Labs SDK `tutorial/ext-algorithms/matrix-multiply`（输出驻留脉动阵列，README 比较 4 种布局）；官方 SDK GEMM 示例 | 专用：`compiler/emit_meshgemm_big.py`（MeshGEMM 结构）、`emit_3dcirc_big.py`（3D c=4）；通用：`blockdag.gemm_dag` + tilegen 矩形块 | 三列 GEMM 实验，CS-3，256×256 PE，4096³，单次迭代，tsc 全网最大周期：WaferLLM 手写 f16 607,121；我们生成的 MeshGEMM 结构 f16 592,243 / f32 2,445,735；3D c=4 f16 425,994 / f32 2,241,406（2026-11-2x）。8×8：64³ 手写 6,043 / 我们 6,217；128³ 19,032 / 18,534（f16）；3D c=4 f16 128³ 14,327 | 3D c=8 (2×4) 与 1×4 分层（模型分别不可行/482k）；2048³、8192³ 交叉点；通用路径生成的 GEMM 上真机（只过了 numpy，5.7e-6）；Tungsten 脉动版同配置 |
| GEMV | A | WaferLLM MeshGEMV（双树归约）；官方 csl-examples GEMV；SC26 poster 树家族（Bine/非平衡/两阶段，已编进 `reduce_tree.py`） | 专用：归约树搜索 `compiler/gemv_tree_search.py` + 段路由 + 展开载体 `gen_gemv_tree.py` | CS-3，8×8，f16，M=N=64/128/256/512：解释器载体 1,646（n=64）vs WaferLLM 215；展开链 415 / 510 / 832 / 1,984 vs WaferLLM 238.6 / 318.4 / 635.4 / 1,752.3；256²，n=4096：展开链 10,802 vs 1,424.1。**batch 1 v1（2026-11-25，CS-3，8×8，n=64，WAIT-all 载体，落地接收，tsc 最大周期）**：f16 searched 531 / kary3 412 / binary 447 / twolevel2 476，f32 671 / 540 / 578 / 609；搜索树垫底，规则树顺序与预测一致 → 模型缺每层等待开销，已加 SEG 项并重拟合（calibration_v2） | **8×8 七棵树**（searched / kary3 / unbalanced25 / bine / twophase4bine / binary / twolevel2，包在 `gemv_tree/hw/`，模型预测 244 < 249 < 254 < 292 < 297 < 307 < 341）+ searched 的 _barrier 对照；256² 树形（需要 PE 类折叠） |
| Cholesky | A | 官方 `csl-examples/benchmarks/cholesky`（秩-1 更新，f32；计时补丁 `chol_3col/col1/add_timing.py`） | 手写 `dataflow.chol_2d/chol_25d/chol_rank1`；通用 `blockdag.cholesky_dag`（+ `--tiles` 用 tilegen 向量化块核） | CS-3，8×8，f32，n=64/128：官方手写 32,613 / 173,449；我们解释器+multicast 最好 94,608 / 235,678；官方策略+我们载体 118,376 / 317,652。分解（n=128）：粒度 −13.6%，布局 −6.5%，载体 −8.1%。**batch 1 v1（2026-11-25，CS-3，WAIT-all 载体）**：通用调度 + 手写标量核 n=64 cyclic = blocked 91,498（正确，2.86e-6）；手写调度精简载体 101,899 / 256,488（第 5 次复现）；tilegen 块核包：结果错误（12.1 / 16.5）但 n=64 用时 25,970——代码生成 bug，已改 tilegen 发射形式，待 `tilegen_check/` 单 PE 包确认 | **精简载体 + tilegen 块核 + 通用调度**，n=64/128（包：`generic/hw/chol_generic_*_tiles`）；三种下沉 A/B（relay / multicast / segments，`--mode`）；重叠 A/B（`_barrier`）；tilegen 后备形式（`_dsdswitch`）；2.5D 分层进通用调度器后再测 |
| TRSM | A | 无公开 WSE 手写实现 | 手写 `trsm_2d`；通用 `trsm_dag` | 模拟器/numpy：对 LAPACK 7e-9 | 真机计时（8×8，n=64/128）；baseline 只能是内部对照（手写 vs 通用）+ 官方 Cholesky 中的 TRSM 阶段 |
| LU（无主元） | A | 无公开 WSE 实现 | 通用 `lu_dag` + tilegen `lu/trsm_lu/trsm_ru` | numpy 指令级 1.5e-5（\|A\|≈64，f32） | 真机；无外部 baseline，与同尺寸 Cholesky 对照 |
| SYRK / 矩形 GEMM | A | 无 | 通用（示例 `examples/syrk_example*.py`、`gemm_rect_example.py`） | numpy 4.3e-6 / 5.7e-6 | 真机（演示"写方程→可运行"） |
| 归约 / 广播（集合通信） | 原语 | HPDC'24 Luczynski 等集合通信代码（开源）；Tungsten `tutorial/ext-collectives`（barrier/broadcast、fabric adder、switch 协议） | `reduce_tree.py` + 段路由 | 未单独测过 | 单独计时链/二叉/K 叉，8–256 PE；校准 `HOP_PT`（现在假设 5，未校准）和 `collectives.py` 常数；与 HPDC'24 数字对照；确认 fabric adder 能否用于我们的归约 |
| Jacobi 5 点 / 9 点 | B 规则 stencil | Tungsten `tutorial/projects/heateq9pt`、官方 SDK stencil 示例；SpaDA 的 GT4Py 用例 | 通用 stencil 模板 `dataflow.stencil_2d(diag=)` + 循环载体 | numpy 0（8×8，64²，T=10） | 真机每迭代稳态周期；校准 `localgen.cost_stencil/cost_stencil9`；与 Tungsten 9 点版同网格对比 |
| Gray-Scott / SWE | B | Tungsten `grid-physics/gray-scott`、`projects/swe` | 可写成 stencil 模板，需要多场 + 非线性本地块核 | 无 | 第二批 |
| 转置 | D 静态置换 | 无专门示例 | L 形静态路由 `transpose_2d` | numpy 0（8×8，b=8） | 真机，校准转弯路由延迟 |
| FFT | D | Tungsten Aviary FFT | 只有代价对象 `fft_1d`，无蝶形块核 | 无 | 先写蝶形块核；第三批 |
| HPCG / SpMV | E 结构化稀疏 | Tungsten `projects/hpcg` | 未做（需要 F 类变长块） | 无 | 第三批 |

## 2. baseline 来源一览

| 来源 | 内核 | 精度 | 备注 |
|---|---|---|---|
| WaferLLM（OSDI'25） | MeshGEMM、MeshGEMV | f16 | 论文在 WSE-2 上测；我们在 CS-3 上重跑了其代码（col1） |
| 官方 csl-examples | Cholesky（秩-1）、GEMV | f32 | Cholesky 用 `add_timing.py` 加计时 |
| Tungsten Labs SDK（`sdr-toolset-cfc8374`） | matrix-multiply、heateq9pt、gray-scott、swe、collectives、FFT、HPCG、sorting-networks | hp/f32 | 需 Linux + glibc≥2.34；模拟器自带；尚未跑过 |
| HPDC'24（Luczynski 等） | 集合通信 | — | 我们的空间代价模型来源 |
| 内部对照 | TRSM、LU、SYRK | f32 | 手写 vs 通用 vs 模型 |

## 2b. SC26 poster 调研（2026-11-24，来源 https://sc26.conference-program.com/posters/ ，只有摘要，无论文/代码）

| poster | 作者 | 与我们的关系 | 可用作 |
|---|---|---|---|
| Exploring Tree-Based Approaches for Collective Communications on Cerebras WSE-3 | Pasqualoni, Canini (KAUST), De Sensi (Sapienza) | 1D Reduce 的树形调度（Bine 树移植、平衡/非平衡二叉树、两阶段变体），官方模拟器上比固定模式最多快 1.63×。和我们的 `reduce_tree.py` 搜索空间重叠；他们是手选几种树，我们是搜索。 | 归约 baseline（树的形状可直接在我们的树对象里复现）；校准 `HOP_PT` 时对照 |
| Communication Strategies for Wafer-Scale Iterative Solvers | Estes, Hanford, Cameron, Leon（LLNL/VT） | 262,144 PE 上 CG 全局点积的链式 vs XY 两阶段归约：小载荷 XY 两阶段快，大载荷链式快，结论"按消息大小自适应选择"。正是我们"树由代价模型按尺寸选"的论点。 | 引用；全网格归约 baseline |
| Algebraic Breadth-First Search on the Cerebras WSE | Belli, De Sensi | 全设备 BFS，PE 网格到 750×750；拐点后最多 89% 时间在集合通信。 | 说明集合通信是瓶颈的论据 |
| Sparse Matrix-Vector Multiplication on Cerebras WSE-3 / Load Balancing and Communication Bottlenecks in SpMV on the WSE-3 | Guidi 组（Cornell）/ Miyajima 组（Meiji） | E/F 类，我们当前范围之外 | 第三批 HPCG/SpMV 的对照 |
| A Naive D3Q27 Lattice Boltzmann on CS-3 | Sakai 等（Meiji） | B 类 3D stencil（1×1×n 格子/PE），83.74 GLUPS，A100 的 17.4× | B 类第二批候选（3D stencil 模板） |
| Linear-Scaling Sparse Matrix Electronic Structure Solver on WSE | Polak 等（LANL） | 稀疏矩阵平方核，比单 GH200 快 31× | E 类，范围外 |
| TEIR: A Tiled Execution IR for Tensor Contractions | Lindner, Breuer（Jena） | CPU（AVX-512/NEON/SME）上的 tiled 执行 IR（kernel×tile×schedule×layout），MLIR 方言，下沉到 LIBXSMM；24 个 TCCG 收缩上 1.5–1.9× | 相关工作：和我们的 tile IR / 映射 IR 同类，但目标是 CPU |

没有找到 SC26 上关于 Cerebras **稠密 GEMM** 的 poster。相关的稠密 GEMM 工作仍是 WaferLLM（OSDI'25）和 Tungsten 的 matrix-multiply 教程。

## 3. 下一批真机实验（按优先级）

1. GEMV 四棵树，8×8，f16/f32（包已生成）——验证搜索排序。
2. Cholesky：精简载体 + tilegen 块核 + 通用调度，n=64/128——对照官方 32,613 / 173,449。
3. 集合通信单独计时——校准 `HOP_PT` 和树模型；256² 的所有树预测都依赖它。
4. Jacobi 9 点 vs Tungsten heateq9pt——第一个 B 类真机点，同时测 Tungsten 载体税。
5. GEMM 分层变体（1×4）与尺寸交叉点（2048³、8192³）。
6. 转置 8×8；TRSM/LU 真机。

## 5. 载体的计算/通信重叠（2026-11-24 晚）

- 改动：`compiler/emit_interp.py`（`AsyncTracker`，新指令 `WAITM mask`，微线程由指令表分配）、`emit_df_unrolled.py`（段边界带 `wait_mask`）、
  `interp_numpy.py`（按队列独立完成接收）、`cost_dag.py`（`overlap=` 开关，默认跟随 `emit_interp.OVERLAP`）、`wc.py gen --barrier`。
- 规则：计算只等写它输入/输出的接收和仍在读它输出的发送；发送/接收各自只等同队列的前一个传输和缓冲区冲突；
  下一子步的传输在不需要任何等待时提前到本子步计算之前（前瞻 1）；循环边界和 END 前等全部。
- 模型预测（DAG 模型，同一调度，关闭/开启重叠）：手写 chol_2d n=64 relay-interp 常数 91,042 → 79,982（−12%）；n=128 223,645 → 211,185（−5.6%）；
  通用 cholesky_dag n=128 lean 常数 127,063 → 126,819（−0.2%）。模型里收益小，因为调度本来就 ASAP、且旧模型没算发送方等待排空的时间；真机见分晓。
- 真机 A/B：batch 1 里 `_barrier` 后缀的 5 个包是旧协议（WAIT-all），同调度同载体，只差协议。
- 所有 numpy 指令级校验在新协议下通过（58 个包，batch1/regen.py）。

## 6. 流式下沉（2026-11-24 夜）

- `compiler/stream_fuse.py`：接收直接被 DSD 操作从输入队列消费，不落内存。两种形式：`RECVADD`（Y += 流）和 `ADDFWD`（输出流 = 输入流 + Y，
  链式归约变成切穿流水线，延迟 ≈ B + k 而不是 k·B）。映射 IR 不变，是下沉决策；`cost_dag` 用同一规则定价，所以搜索按流式形式排。
- 结果：8×8 f16 n=64 旧搜索树 244（落地）→ 232（流式），流式下的新穷举最优 217；n=512 新最优 1538 = Bine-on-a-line 树。
- segments 下沉新增 `rect` 轴：一棵多播树到二维目的地集合（先行后列），fabsim 校验通过。
- 校验：84 个包 numpy 指令级全部通过；SDK 上未试过 `@fadds(fabout, fabin, mem)` 的 async 形式（Tungsten 的 fabric adder 是这样写的）。

## 7. tilegen 的 fabric 操作数（2026-11-24 深夜）

- `tilegen.Kernel(..., streams={...})`：块核的某些参数声明为流，生成的函数接收队列号而不是存储偏移，DSD 指令直接读 `fin<q>`。
  向量化器检查唯一合法用法：恰好一条向量语句、按顺序、每个元素一次。哪些参数真的是流由调度决定（`single_use_receives`），
  边界块缺邻居时用内存里的零条带，得到不同实例（`stencil5_8x8_snw` 等）。载体从接收子步起保留该输入队列直到块核运行（这些条带没有 RECV 指令）。
- 第一个用例：5 点 stencil，4 条 halo 从 fabric 直接读。numpy 执行器 vs 参考 5.96e-8（8×8，64²，T=10）。
- 模型（lean 常数，稳态每迭代）：手写核 566（flops×rate，未校准）；tilegen 核 1,173，流式=落地——8 字条带早就到了，核 927 周期才是瓶颈。真机能看出的是省掉的 RECV/WAITM/缓冲，以及这种形式能否编译。
- 包：`stencil/*/stencil5_8x8_64x64_T10_f32_tiles_streamed`（batch 1 已加，34 个/方言）。

## 4. 每个点要记录的内容

- 机器与 SDK 版本；网格；尺寸；精度；载体（解释器 / 展开 / 专用发射器）；下沉（relay / multicast / 段路由）。
- 指标：`run.py` 的 max abs error 与 max/min 周期；模型预测值（哪个模型、哪组常数）。
- 把结果填回本表"已测"列，并把模型/实测比写进 `experiments/<kernel>/README.md`。


## 8. batch 2：载体改成手写形式（2026-11-25）

对照官方 `csl-examples/benchmarks/cholesky/pe.csl`，生成代码和手写代码的三处差别——块核每条语句现造 DSD、段协议多一次任务往返加 switch、relay 存储转发——已全部改成手写形式并设为默认（`tilegen.EMIT_FORM="hoisted"`、`emit_df_unrolled.PROTOCOL="direct"`、`gen chol/dag --mode segments`），A/B 开关 `--materialised` / `--task-protocol` / `--mode relay`。新增 `compiler/csl_tile_exec.py` 执行发射出的块核 CSL 文本并与 IR 解释器比对（11 核 × b∈{8,16} × 两形式全部 <1e-3）。46 个包在 `experiments/batch2/`，README 列了上机顺序与对照数字。证据链：单 PE chol n=8 3,606 vs 模型 1,542（tilegen_check v1，CS-3）；n=64 70,889 vs 官方 32,613，n=128 206,769 vs 173,449（batch 1 v2，CS-3）。


## 9. 回归、定位、端到端（2026-11-26 下午）

- `python tests/regress.py [--quick]`：一条命令跑完整条验证链——块核发射文本 == IR 解释器（csl_tile_exec）；符号程序 == 手写 DAG、参数化调度 == 展开调度、PE 局部视角 == 全局（blockprog）；符号 2.5D Cholesky（verify + LAPACK + PE 视角）；角色程序 numpy 模型 == 展开 numpy（parametric，20 组）；分层重写正确性（layering）；batch 2 全部角色包的 Python 镜像执行（check_role）；全部展开包的 selfcheck + csl_lint；非 quick 时再生成 4 个代表性包过指令级执行器。结果写 `tests/regress_last.json`。改 tilegen / emit_* / expand_df / parametric 之后必须跑。
- `wc.py gen dag --trace`：指令级执行器的每次写回和块级参考逐一对照（`make_initial_store.run_numpy(trace=)` + `interp_numpy.TRACE`），第一处偏差定位到 (PE, pc, op, 块, 第几次写)。块核抛异常时也带出已记录的偏差。用一个人为改坏的 TILE 偏移验证过：定位到改坏的那条指令。
- `wc.py auto --alg chol --grid 8x8 --n 128 --b 8 [--blocks 8,16] [--layers 1,2,4] [--trees ...] [--role] --out DIR`：端到端——搜索 (c, 树, 层模式, 平移, b) → 代价模型选最优 → 生成展开包（segments，色不够自动退 relay）和角色包；`DIR/auto.json` 存排名前 20 的候选。
- `experiments/batch2/make_bundle.sh`：把 hw 包 + 运行顺序 + 结果模板 + `run_all.sh`（按顺序跑、每包一行 CSV、失败继续）打成上机用的 zip。

## 10. 对称折叠布局（2026-11-26 晚）

问题：Cholesky 只有下三角有块，cyclic 布局 home=(i%h, j%w) 在 8×8 网格上 n=64（nb=8）只用 36/64 个 PE，n=128 用 64/64 但 flop 负载均衡只有 0.39（`blockdag.schedule` 逐 PE flop 之和 / (64 × 最大)）。

做法：`dataflow.placement(kind)` 新增布局族（`--place` 全部走它）：`mirror_band`（(i//h + j//w) 为奇数的 h×w 块片整片转置到 (j%h, i%w)）、`mirror_par`（(i+j) 奇数的块转置）、`mirror_col`（奇数块列转置）、`bc2`（2×2 超块循环）。`layering.search(place_kind="cyclic,mirror_band" | "all")` 把布局当成和 c/树/shift/b 并列的搜索维度；`wc.py auto --place` 默认 `cyclic,mirror_band`，最优的布局名写进 `auto.json` 并传给 `gen dag`。角色程序（`blockprog.Placement`）只支持 cyclic/blocked 的 PE 侧求逆，折叠布局目前只走展开路径。

数字（cost model calib2，`blockdag.schedule` + `cost_dag.simulate(S,5,0.5,5,relay=False,HOP_PT=1,contention=True,SEG=40)`，numpy 结果与 cyclic 一致，err 0）：

| n | cyclic | mirror_band | mirror_par | mirror_col | bc2 | mirror_bc2 |
|---|---|---|---|---|---|---|
| 64 (nb=8) | 34,905 (36/64 PE) | 34,905 (36/64) | 34,905 | 34,875 | 58,518 (10/64) | 58,360 |
| 128 (nb=16) | 108,722 (64/64, 均衡 0.39) | **99,948** (64/64, 0.37, 435 组播 vs 240) | 108,565 | 111,858 (48/64) | 131,045 | 130,379 |
| 256 (nb=32) | 435,974 (均衡 0.59) | **397,242** | 432,647 | 531,664 | 511,998 | 509,878 |

n=64 时 b=8 只有 36 个下三角块，任何布局都只能占 36 个 PE：折叠对 n=64 没用，n=64 要靠 2.5D（`layering_chol_8x8_64_place.json`：c=4 mod shift(0,2) chain 32,636，cyclic 和 mirror_band 一样）或更小的 b。
布局 × 分层联合搜索（`layering_chol_8x8_128_place.json`，n=128，trees binary,chain）：最优 mirror_band c=4 mod shift(2,0) chain 88,908；cyclic 最优 97,757；2D mirror_band 99,948。

限制（真实）：mirror_band 的 segments 下沉在 n=128 需要 >22 个静态色（cyclic 17 个；`fabric.allocate` 贪心着色，换段的顺序——按度、按长度、8 次随机——都不够），`gen_lean` 退化成 relay。两个包 `chol_mirror_band_8x8_128_tiles`、`chol_25d_mirror_band_c4_s20_chain_8x8_128_tiles` 都过了指令级执行器（误差 5.7e-06 / 1.7e-04），但硅片上只和 `_relay` 包可比。要在 segments 下沉里用折叠布局，必须做色的分时复用（switch 位置 / 子相位），即待办第 9 项。

## 11. stencil 的第二种映射：一列一 PE（2026-11-26 晚）

`dataflow.stencil_col(h, w, Z, T)`：每个 PE 持有一个 (x, y) 点的 z 列（Z 个 f32）和一列 tmp；halo 就是整列本身——每步把整列发给 N/S/W/E 四个邻居，不需要 `halo` 抽边；为避免"发送 u 的同时就地改写 u"的冲突，循环体是两个半步（u→tmp、tmp→u），T 必须为偶数。块核 `tilegen.k_stencil_col`：out = 1/6 (n + s + w + e + shift(u, ±1))，7 条向量语句，四个邻居列各只被一条语句读一次，所以可以作为 fabric 流直接进 DSD 运算（和 `k_stencil5` 的 halo 流同一机制）。入口：`wc.py gen stencil --mapping column --Z 64 --T 10`。

这正是 csl-examples `25-pt-stencil` 和 EPCC wse-stencil（MLIR→CSL）用的映射，所以 stencil 现在有两个映射点可搜：块映射（bx×by 一 PE，2D 5/9 点）和列映射（一点一 PE，z 成向量，3D）。验证：`csl_tile_exec` 发射的 CSL 文本 vs IR 解释器 0.00e+00（Z=64/256，两种形式）；包 `experiments/batch2/hw/stencil_col_8x8_Z64_T10` 指令级执行器 vs numpy 3D 参考 0.00e+00（误差为 0 是因为加法顺序和参考完全一致），lint OK，8 色、每 PE 4 收 4 发队列。回归套件新增 `gen stencil column-per-PE 4x4 Z=16`。

## 12. 块稀疏层（备选扩展，2026-11-26 晚；`sparse.py`，`wc.py search sparse`）

进入稀疏的最小一步：**同一个块 DAG，按块级结构非零模式剪枝**，下游（映射、成本、发射）一行不改。规则 `SKIP_IF_ZERO`：更新（gemm/syrk/gemm_add/gemm_sub）的 A 或 B 操作数为结构零块则删掉该 op（C 不变）；求解（trsm/trsmrt/trsm_lu/trsm_ru）的右端块为零则删掉（结果为零块）；chol/lu 对角不删。按 DAG 顺序符号执行一遍就得到填充（块级符号分解）。幸存 op 仍要读的零块（初始为零的 C、零右端）保留成 `zero_init` 块。模式来源：`block_pattern(A, b)`（numpy/scipy）、`banded(nb, bw)`、`random_blocks(nb, density)`；正确性以**稠密调度在同一个稀疏矩阵上的 numpy 结果**为参考。

数字（8×8，calib2，`sparse.py --alg … --pattern …`，err = 剪枝后 vs 稠密调度，全部 0）：

| 算法 | n | 模式 | b | 稠密 ops → 剪枝后 | 稠密 calib2 → 剪枝后 | PE 使用 |
|---|---|---|---|---|---|---|
| chol | 128 | band:2 | 8 | 816 → 88 | 108,722 → 73,081（mirror_band 99,948 → 73,076） | 64 → 24 |
| chol | 128 | band:2 | 16 | 120 → 40 | 145,349 → 145,349 | 36 → 21 |
| lu | 128 | band:2 | 8 | 1,496 → 131 | 113,811 → 64,165 | 64 → 40 |
| gemm | 128 | A random 25% | 8 | 4,096 → 1,856 | 123,733 → 77,494 | 64 → 64（均衡 1.00 → 0.72） |
| gemm | 128 | A random 25% | 16 | 512 → 304 | 77,153 → 57,353 | 64 |
| chol | 256 | random 30% 对称 | 8 | 5,984 → 5,344 | 435,974 → 413,014 | 64 |

读法：带状分解删掉 90% 的 op 但 calib2 只降 1/3——关键路径（沿带的依赖链）没变，并行度就是带宽，b=16 时剪枝对时间完全没影响（29 步不变）；随机 30% 的 Cholesky 填充后几乎变稠密（只删 11%），这正是需要**重排序**（带宽/填充最小化）这一维的证据。gemm 剪枝后组播数反而上升（512 → 868）：稠密版一次行组播服务整行，剪枝后退化成按块单发，这是映射层该优化的点（按非零模式合并组播目的地）。

还没做：块内稀疏（非零块仍是稠密块核）、数据相关的消息长度、主元、重排序、按模式特征选算法（CereSpMM 的决策树那一层）。回归套件加了 `block-sparse prune` 阶段（4×4，三个算法，err 0）。

## 13. SpMV / SpMM：CSR 瓦片（2026-11-26 晚；`sparse.py` 后半，`wc.py gen spmv` / `search spmv`）

块稀疏层之后的第二步：**PE 之间的数据流不变，PE 内部换成压缩格式**。SpMV/SpMM 的通信就是 GEMV 的广播 + 归约（B 类）：x 的第 j 段放在 (0, j) 沿列组播，PE (i, j) 持有瓦片 A_ij（n/h × n/w），部分和 P_ij 沿行按树归约到 (i, 0)。瓦片在 f32 存储里打包成 CSR：`[nrows, nnz, rowptr[nrows+1], col[nnz], val[nnz]]`（整数以 f32 精确保存），`DFSchedule.pack` 钩子让 `make_initial_store` 写入打包形式而 numpy 语义仍用稠密瓦片。两条新 op：`spmv_csr`（op 30，标量：每非零一次 `acc += val * x[col]`，循环边界数据相关——这正是 tilegen 表达不了、只能手写的部分）和 `spmm_csr`（op 31，每非零一条长度 N 的 `@fmacs`，P、X 行主序）。成本：`S.op_cycles` 按瓦片 nnz 计，常数 `SPMV_CYC_PER_NZ=7`、`SPMM_CYC_PER_NZ=6`+N、每行 4——**都是待硅片校准的占位值**。

数字（8×8，n=512，元素随机密度 5%，nnz 13,478，最大瓦片 282，nnz 均衡 0.75；`wc.py search spmv`）：SpMV chain 2,676 / binary 2,620；SpMM N=8 chain 6,890 / binary 6,834（calib2）。两个包 `spmv_csr_8x8_512_d05_binary`、`spmm_csr_8x8_512_d05_N8_binary` 过了指令级执行器（1.9e-06 / 3.8e-06）和 lint，列入 RUN_ORDER 第 17 项。搜索维度现在是：树（chain/binary）× N × 网格；还缺的是按 nnz 的**布局均衡**（行/列置换把重的瓦片摊开）和 CSR 之外的瓦片格式（ELL 可向量化）。

对照：`baselines/community/cerebras-spmv`（HLRS，ISC26，WSE-3）、官方 `spmv-hypersparse`、CereSpMM（SpMM，GPL，未拷）。已知限制：同一进程里连续 build 两个稀疏包会在第二个上触发 segments 校验的状态残留（CLI 每次一个包，不受影响）。

### 13b. 瓦片格式维度（2026-11-26 晚）

对照 CereSpMM（SC'26 投稿，`baselines_src/more/CereSpMM`）：它的 SA-BB 通信 = 我们的 `spmv_dag`；它的三种格式核 + 决策树选格式，在我们这里变成块核层的一个搜索维度：`FORMATS = csr / coo / ell / dia`，每种有打包布局（`pack_tile`）、手写 CSL 核（`localgen.csr_kernels`，op 30–37）、执行器语义和成本 `tile_cycles(stats, fmt, N)`；`--format auto` 对每个瓦片取模型最便宜的格式（CereSpMM 按整个矩阵选一种，我们按瓦片选）。dia 核是真正向量化的稀疏核：每条对角线一条 `@fmuls`（元素乘进瓦片自带的 scratch）+ 一条 `@fadds`；SpMM 的 dia 是每 (对角线, 行) 一条长度 N 的 `@fmacs`。`matrix_features(A)` 给出 CereSpMM 选择器的四个统计量（平均行长、行长 CV、覆盖 90% nnz 的对角线数、DIA padding 比）。

数字（8×8，n=256，`spmv_search`，calib2，err 全部 <1e-5）：

| 模式 | 特征 | N | csr | coo | ell | dia | auto（选法） |
|---|---|---|---|---|---|---|---|
| elem:0.05（随机 5%） | avg 13.7，CV 0.24，90% nnz 要 320 条对角线 | 1 | 1,020 | 985 | 1,917 | 2,956 | 985（coo×64） |
| | | 8 | 2,774 | 2,698 | 4,381 | 15,932 | 2,698 |
| eband:3（带宽 3） | avg 7.0，CV 0.05，7 条对角线，dia_pad 1.01 | 1 | 1,874 | 1,958 | 1,958 | **766** | 766（dia×8 + coo×14：对角瓦片 dia、带边角瓦片 coo） |
| | | 8 | 4,240 | 4,324 | 4,408 | 3,888 | 3,888 |
| mix:0.02:2 | avg 9.9，CV 0.22，227 条对角线 | 1 | 1,622 | 1,673 | 2,365 | 2,093 | 1,622（csr 5 / coo 56 / dia 3） |

硬件包（RUN_ORDER 第 18 项）：512² 带宽 3 的 SpMV dia 1,328 vs csr 3,684；混合矩阵 SpMM N=8 auto 10,693。所有格式常数都是占位，第 17/18 项的硅片数用来拟它们；拟完之后"auto"才有意义。回归套件加了 `sparse tile formats` 阶段（3 模式 × 4 格式 × N∈{1,4} numpy 全对）和 `gen spmm auto-format` 包阶段。

CereSpMM 还有而我们没有的：f16 值 + f32 累加的稀疏路径（载体支持 f16，稀疏核没写）；全片 1170×755 规模（需要 SpMV 的角色程序载体）。它没有而我们有的：驻留操作数可选、归约树族、按瓦片选格式、块级剪枝（它的 BCSR 就是我们的块稀疏层）。

## 14. 方程驱动的 stencil：Tungsten 的三个应用（2026-11-26 晚；`stencil_eq.py`）

之前 stencil 是手写模板（`stencil_2d`/`stencil9_2d`/`stencil_col`），agent 的插件接口接不上。现在一个 stencil 应用是一个小规格——这就是 agent 要写的输入：

```python
StencilApp(name, fields, radius, body=[Phase(exchange=[...], update=fn(K, A), reads, writes), ...], reference, bc, static)
```

字段（随时间变的）、静态系数场、半径、边界（periodic / zero / reflect）、两个时间步的循环体（每个相位 = 交换哪些场的 halo + 一个 tilegen 更新核，核就是对 `A["i<field>"]("i+di","j+dj")` 的表达式），以及一个 numpy 参考（全局场，一步）。瓦片是带 ghost 环的 FRAME（(bx+2r)×(by+2r)），更新核读一个数组、常数偏移，tilegen 把每一项向量化（fmuls/fmacs 链；新加了逐元素乘 `@fmuls(dst, dsd, dsd)` 和标量 min/max）。halo 交换 = 三个普通块 op（xstrip → fillcols+ystrip → fillrows）+ 两次发送；角由第二次交换顺带捎上；反射边界用自己的条带填 ghost。下游（`blockdag.schedule`、下沉、发射器、执行器）一行没改。

三个应用（按 Tungsten `projects/*` 的方程和 test.rc 配置）：heateq9pt（9 权重、周期）、gray-scott（两场耦合、9 点拉普拉斯 + u·v² 反应 + [0,1] 钳位、反射）、swe（η/u/v 交错网格 + 四个静态系数场 + 一个 scratch 场，每两步六个相位、就地更新、第二步 v 先于 u）。验证：块核解释执行 vs numpy 参考——heateq 0.0、gray-scott 4e-07、swe 3e-06；八个包都过指令级执行器（≤5e-07）和 lint（RUN_ORDER 第 19 项）。

模型（calib2，每时间步）：heateq9pt 4×6 PE × 2×2 格 739、8×8 × 8×8 格 2,421；gray-scott 2×2 × 4×4 格 4,513、8×8 × 8×8 格 12,752；swe 8×8 × 1×1 格 1,516、2×2 × 4×4 格 2,711、8×8 × 4×4 格 2,751。对照 Tungsten 模拟器总周期（`baselines/tungsten_labs/RESULTS_sim_2026-11-26.md`）：heateq9pt 7,724（t1：4×6、N=2、30 步 → 约 257/步）、gray-scott 15,816（2×2、4×4 格、10 步 → 约 1,582/步）、swe n8 24,522（8×8、NC=1、50 步 → 约 490/步）。**模型说我们在这些小配置上慢 3 倍左右**：每时间步要 6 个子步（swe 18 个），每个子步一次段协议往返（SEG=40）加排空，而 Tungsten 一个时间步就是一次 sendrecv + 一次 compute；格子一大（8×8 格）计算占主导，差距应收窄。这正是第 9 项（切边缘 / 去排空）和角色程序的用武之地；硅片数出来再说。

这组比较放论文一小节：方程规格 ↔ Tungsten 的 .w 程序（行数、每步周期、agent 能否写出规格）。

## 15. 块核的 2-D 向量化（2026-11-26 晚；`tilegen.VECTORISE_2D`）

第 14 节差距的第一项：tilegen 原来把二重循环向量化成"外层标量循环 × 内层 1-D DSD"，9 点 stencil 的 update 核 = 9 个权重 × bx 行条指令。新规则（`vectorise()` 规则 0）：一个循环的唯一子节点是另一个循环、其语句沿两个变量都可向量化、边界矩形且为常数时，每条语句发成**一条 `mem4d_dsd` 操作**（`|r, c|{R, C} -> store[r*s1 + c*s2]`，两个循环的下界折进基址），和 Tungsten `∀i ∀j` / 官方 stencil 手写核同一形式；成本 = 一次 DSD 建立 + R·C 个元素。两种发射形式（hoisted / materialised）都支持；`csl_tile_exec` 加了 2-D DSD 的执行，全部 LIBRARY 核 × b∈{8,16} × 两形式仍然 <1e-3；`VECTORISE_2D=False` 保留 1-D 形式做 A/B（包 `heateq9pt_8x8_t8_T10_1d`）。

模型变化（tilegen 成本，calib2 每时间步）：heateq9pt update 核 2×2 格 420 → 154，8×8 格 2,060 → 627（72 条指令 → 9 条）；每步 4×6×2×2 739 → 409，8×8×8×8 2,421 → 924；gray-scott 8×8 12,752 → 6,193（剩下的大头是两条标量钳位：64 格 × 2 × 26 周期，没有向量 min/max 的形式）；swe 8×8 NC=1 1,516 → 1,236、NC=4 2,751 → 1,583。稠密核也受益：chol b=8 1,512 → 1,353，trsmrt 1,259 → 1,100（gemm/lu 的内层已是一维最优，不变）。**硬件未验证 mem4d 在 2026-05 真机后端上的行为**，这就是 `_1d` A/B 包的用途。

## 16. 视图消息：halo 直接从 frame 收发（2026-11-26 晚；`dataflow.view_name`，`stencil_eq.HALO="views"`）

第 14 节差距的第二项。IR2 的消息从"整块"推广到"块上的矩形视图"：块名 `base@r0.nr.c0.nc>r1.c1` 表示发送者 base 块的 r0.. 行 c0.. 列（nr×nc 词），落到接收者**自己的** base 块 r1.. 行 c1.. 列。视图名就是普通块名（不含下划线），所以调度、下沉、验证器（`_holds_view`：持有块即持有它的视图）、队列检查都原样通过；只有发射器在解析到视图名时把 `st.get` 换成"frame 偏移 + 行列偏移"，并登记几何（`VIEW_GEOM`），`AsyncTracker.post` 据此发 `SEND2`/`RECV2`（op 38/39：队列、偏移、行数、列数、行步长、微线程），危险检查按包围跨度算；pe.csl 里按用到的 (行数, 列数, 步长) 声明 `mem4d_dsd`，发送 `@fmovs(fabout, @increment_dsd_offset(view_RxC_sS, off))`、接收 `@fmovs(view…, fabin)`；两种载体和指令级执行器都实现了。DAG 侧 halo 变成 `view`（发送者）/`land`（接收者）两个零代价 op——发射时不产生任何指令，只提供依赖顺序；反射边界的边缘 PE 保留一个本地小核（缺哪边补哪边）。每个时间步两轮通信 + 一次计算，和 Tungsten 一样；四个拷贝核没有了。

正确性：三个应用、八个包全部过指令级执行器（heateq 0.0、gray-scott ≤4.8e-07、swe ≤4.2e-07）、lint；`heateq9pt_4x6_t2_T30_strips` 保留条带形式做 A/B。顺带修了 tilegen 的一个漏洞：依赖判定里的符号维度（r、bx）没有代入常数，导致同数组带常数偏移的拷贝（reflect）退化成标量——现在向量化了。

模型（calib2 每时间步，条带 → 视图）：heateq9pt 4×6×(2×2) 409 → 379，8×8×(8×8) 924 → 852；gray-scott 2×2×(4×4) 2,125 → 1,929，8×8×(8×8) 6,193 → 5,970；swe 8×8 NC=1 1,236 → 1,065，2×2 NC=4 1,543 → 967，8×8 NC=4 1,583 → 1,327。模型里的收益比预想小，因为 2-D 向量化之后拷贝核本来就只剩 30 周期一个，而模型对子步的计费是"每个有等待的步 SEG=40"，两种形式都是每相位两轮等待——真正的差别（任务往返、排空、指令数）要硅片才看得到；和 Tungsten 剩下的 379 vs ≈257 现在落在 SEG/TASK 这两个常数上。

## 17. 稀疏搜索空间对齐已有实现：x 流水线维度 `xp`（2026-11-27；`sparse.spmv_dag(xp=)`，`wc.py search spmv --xp 1,2,4`）

目的不是复刻官方/HLRS/CereSpMM 的代码，而是让搜索空间囊括它们的设计点（对照表见 `baselines/SPARSE_GAP.md`）。读完三份代码后缺的维度有五个：`xp`（x 分段流式，官方“列车”）、`nnz_balanced`/`reorder`（放置与重排）、`dtype`（f16 乘 f32 累加）、`stationary`（Shah et al. 的 H 驻留、A 流过）、`msg=sparse`（y 发值+行号）。本节做第一个。

**机制**：x_j 切成 xp 段 x/x1/…（各 cb/xp 行），A_ij 存成 xp 个列条 A/A1/…（各自按选定格式打包），DAG 里每个条一个 op `P_ij += A^s_ij x^s_j`。没有新内核——块核与 xp=1 完全相同，只是列数变窄；调度器看到的是“第 s 段到了就能算第 s 个 op”，收与算的重叠由静态调度自然得到。xp=1 退化为原来的一次性整列多播。

**模型数（8×8、n=512、随机 5%、calib2，`search spmv --xp 1,2,4`）**：

| | xp=1 | xp=2 | xp=4 |
|---|---|---|---|
| N=1 csr binary | 2,620 | 2,809 | 3,388 |
| N=1 coo binary | 2,646 | 2,579 | 2,629 |
| N=8 csr binary | 6,834 | 6,307 | 6,845 |
| N=8 coo chain | 6,916 | 6,065 | 5,707 |
| N=8 dia (eband:3) chain | 6,843 | 12,064 | 22,890 |

模型的判断：SpMM（N=8）上 xp 有 8–17% 收益；SpMV（N=1）csr 上反而变差，因为每条列条多付一份行指针（`SPMV_ROW × nr × xp`）；dia 每条列条要重新列对角线，开销翻倍。**但 gen 时的 segments 模型对同一对包给出 9,156 → 9,318（xp=2 略差）**，两个模型对“收与算重叠能不能兑现”意见不一致——这是 RUN_ORDER 第 20 项要硬件回答的问题。两个包 `spmm_csr_8x8_512_d05_N8_binary_xp2`、`spmm_coo_8x8_512_d05_N8_chain_xp4` 过执行器和 lint。

**与官方列车还差的**：官方是双向（x 从列中间向南北两边流）且每个 PE 转发，我们是从 (0,j) 单向静态多播；双向等价于把多播源放列中点，列入下一步（`x_src ∈ {top, mid}`）。

## 18. 稀疏搜索空间对齐（二）：重排 `reorder` 与分块边界 `split`（2026-11-27；`sparse.reorder/partition`，`wc.py search spmv --reorder --split`）

`baselines/SPARSE_GAP.md` 列出的第二组缺维：官方 spmv-hypersparse 靠外部 `util/analyze.cpp` 重排矩阵做负载均衡，HLRS 按行条带均分行数（不均分 nnz）。现在都是搜索点：

- `reorder ∈ {none, rcm, nnzsnake}`：计算前的行/列置换 A' = A[p][:, q]，y' = (A x)[p]。`rcm` 是 scipy 的 reverse Cuthill–McKee（带宽缩减，对带状/网格矩阵有利）；`nnzsnake` 按行 nnz 降序蛇形发牌给 h 个行块、列同理，让等大小的块 nnz 接近。
- `split ∈ {uniform, nnz}`：块边界等分，或按 nnz 累计等分（块大小不等，每块至少一行/列）。调度、词数、归约消息长度都按 `g.rbnd/cbnd` 走，`xp` 的段边界也在不等块上按比例切。
- 新测试矩阵 `plaw:<avg>[:alpha]`：幂律行度 + 偏好连接列（图类矩阵）。

**模型数**（8×8、n=512、N=1、binary 树、calib2，`search spmv --xp 1 --reorder none,rcm,nnzsnake --split uniform,nnz`）：

| 矩阵 | none/uniform | none/nnz | rcm/uniform | nnzsnake/uniform | nnzsnake/nnz |
|---|---|---|---|---|---|
| elem:0.05（均匀随机，CV 0.19），auto | 2,620 | 2,620 | 2,788 | 2,389 | 2,389 |
| plaw:12（幂律，CV 2.46），auto | 2,101 | 1,706 | 3,124 | 1,737 | **1,662** |
| plaw:12，csr | 2,138 | 1,911 | 3,124 | 1,818 | 1,852 |

读法：均匀随机矩阵上 `split=nnz` 等于 uniform（nnz 轮廓平），只有 nnzsnake 的 9% 有用；幂律矩阵上两维合起来 −21%，瓦片 nnz 均衡度 0.45 → 0.77。RCM 在幂律矩阵上反而把 nnz 挤到角上（均衡度 0.28），搜索会自己不选它——它该赢的是 `eband`/网格类矩阵。两个包进 batch 2（RUN_ORDER 第 21 项）。

**还差**：`nnzsnake` 和 `nnz` 都只均衡 nnz 数，没有把 `tile_cycles`（格式相关）当均衡目标；y 的回映射在 host 端，没进包。

## 19. SpMV 的五个搜索轴是恒等式闭包的子集（2026-11-27；`spmv_egraph.py`，`wc.py ir spmv`）

问题：§13/§17/§18 的轴（h×w 分块、xp、split、tree、reorder，以及还没建的 stationary）是我读完三份基线代码后手写的。它们是不是少数恒等式的推论？如果是，没被列出的设计也在空间里；如果不是，每来一篇论文就得加一维。

**项语言**：`blk(A, x, r0, r1, c0, c1)` = 子矩阵 A[r0:r1, c0:c1] 乘 x[c0:c1]，即 y[r0:r1] 的一个部分和；索引用粗单元（8 行单元 × 16 列单元，对应 h=8、w=8、xp=2）。根 `spmv(A, x) = blk(A, x, 0, R, 0, C)`。

**恒等式（算法层的全部）**：

| | 规则 | 枚举轴里的对应 |
|---|---|---|
| I1 | 列切分 `blk(c0,c1) = add(blk(c0,m), blk(m,c1))`，任意 m | w 个 PE 列、xp 段、split=nnz 的列边界——都是不同的切点；两级切（先 w 再 xp）与一级切 w·xp 同一 e-class，因为区间自然复合 |
| I2 | 行切分 `blk(r0,r1) = cat(blk(r0,m), blk(m,r1))`，任意 m | h 个 PE 行、split=nnz 的行边界 |
| I3 | 加法交换律 | tree 的方向 |
| I4 | 置换 `spmv(A,x) = unperm(spmv(perm(A,p), permv(x,p)), p)` | reorder |
| I5 | 转置 `spmv(A,X) = T(spmv(T(X), T(A)))` | stationary（第一个 operand 驻留是映射层约定，所以"谁驻留"在代数上就是转置） |

值得记一笔的：加法/拼接的**结合律和 add-cat 交换**（先按列条归约再拼、还是先拼再归约）**不是规则**——`blk` 本身代表区间上的和，I1/I2 以不同顺序作用就得到所有连续区间的括号方式。最初我把结合律、交换律、交换规则都写成显式重写，4×8 单元就把内存打爆（I4/I5 写成对 `spmv` 的重写还会 perm(perm(…)) 无限嵌套）；去掉之后 8×16 单元 8 轮饱和 0.2 秒（`spmv_egraph.py 8x16` 的输出）。

**结果**（`python wc.py ir spmv`，8×16 单元，N=2）：

- 枚举轴的 10 个点全部可推导：h=8 w=8 × {xp 1,2} × {chain, binary}（4 个）、split=nnz 行 `[0,1,2,3,4,5,6,8]`、split=nnz 列 `[0,1,2,4,6,8,10,13,16]`、reorder rcm / nnzsnake、三者叠加（nnzsnake + 不等行块 + xp=2）、stationary=X。
- 闭包里有而**五个轴表达不了**的 4 个成员也可推导：每个 PE 列不同的 xp（列 0 切两段、其余不切）；两条归约"列车"在中间汇合（左半 binary、右半 chain，官方双向列车的归约形态）；先对整条列条归约再拼接（HLRS 1-D 布局是 w=1 的特例，这是它的 w 路对偶）；stationary=X 叠加 reorder。
- 4 个错误程序被拒绝：丢一个列块、列块重叠 [0,2)+[1,4)、只置换 x 不置换 A、行拼接顺序反。

**这证明了什么，没证明什么**：证明了 sparse.py 的五个轴（含未建的 stationary）是 I1–I5 闭包的真子集，枚举不是空间的边界。没证明的：(1) 闭包的边界仍由规则集决定——`msg=sparse`（y 发值+行号）、`dtype`（f16）不在代数层，前者是消息表示、后者是块内核表示，属于 §12 之后要定的第 2 层（块内核）而不是这里；(2) 这个 e-graph 只是存在性检查（`eg.check`），还没有接代价抽取——把 `cost_dag` 接到 e-graph 抽取上、让 `spmv_dag` 从抽取结果而不是从五个参数生成，是下一步，也是动 DAG 层接口的那一步；(3) 单元粗度 8×16 是为了 e-graph 大小选的，不等切点只能落在单元边界上。

### 19.1 两个设计决定（2026-11-27 中午）

**粒度：不用固定粗单元，用数据相关的候选切点集。** 证据（8×8、n=512、N=1、binary、auto 格式、calib2；把 `partition(.., "nnz")` 的精确边界吸附到固定单元网格后重新建图算代价）：

| 矩阵 / 重排 | uniform | nnz 精确 | 吸附到 64 单元 | 32 单元 | 16 单元 |
|---|---|---|---|---|---|
| plaw:12 / none | 2,101 | 1,706 | 1,830 | 2,239 | 2,004 |
| plaw:12 / nnzsnake | 1,737 | **1,662** | 1,698 | 1,892 | **2,839** |
| plaw:12:1.2 / none | 2,005 | 1,642 | 1,950 | 1,950 | 1,764 |
| plaw:12:1.2 / nnzsnake | 1,710 | 1,466 | 1,602 | 1,602 | 1,507 |
| elem:0.05 / none | 2,620 | 2,620 | 2,620 | 2,620 | 2,620 |

16 单元（§19 e-graph 用的粒度）把 nnz 切分的收益全部吃掉甚至反超 uniform；64 单元（每单元 8 行）仍损失 2–19%。所以 e-graph 的索引单元改为：候选切点集 S_r、S_c = ∪_k {uniform k-cut} ∪ {equal-nnz k-cut}，k ∈ {h, 2h, 4h}（列同理，含 w·xp），再并上 0 和 n，排序去重，封顶 ~32 点/维；单元 = 相邻候选点之间的区间（不等长）。e-graph 里的整数是候选点的下标，所以 §19 的 I1/I2 规则不变，只是单元边界从等距变成"所有可能有用的切点"。代价：|S| ≤ 32 时 e-graph 规模与 §19 的 8×16 同量级（0.2 s 级）。

**代价：区间和的代价不是叶子之和，所以把映射写进项里，用递归二分映射让代价可复合。** 每个项节点带一个 PE 矩形；I1/I2 切分时子节点的 PE 矩形要么**不相交**（把父矩形沿同一方向二分：并行，代价 = max(子) + 跨矩形的消息代价，距离 = 两矩形的间隔），要么**相同**（串行，这就是 xp：同一 PE 上两段）。串行时用流水公式而不是简单求和：节点状态 (w, c) = (入站词延迟, 计算)，串行 = w₁ + max(c₁, w₂) + c₂，这样 xp 的"收与算重叠"在抽取时就被算到，不用等 cost_dag。叶子代价 = 现有 `tile_cycles(nnz(区间), 格式)`，格式按叶子 argmin。这个代价函数对子代价单调，所以 e-graph 上的抽取是标准的不动点 DP。它**不算**争用和 relay 回退，所以抽取出 top-K（结构不同的）候选后再用 cost_dag/calib2 重排——两级：e-graph 抽取做剪枝，calib2 做裁决，硬件做校准。

这个决定覆盖现有五轴的映射：8 个 PE 列 = 三层列向不相交二分；xp = 再一层相同矩形的切分；nnz 切 = 不等索引切配等 PE 切；chain = 反复 (1 | 其余) 的不相交切，binary = 对半；混合列车 = 左右子树各自不同。不覆盖的：同一 PE 持有不相邻区间（需要非二分映射）——先不要。

**补记（2026-11-28，batch2b A3）**：硅片在 2.5D 上判 lean 对、calib2 错（2D 68,701 vs 2.5D 70,458 周期，lean 同向，calib2 反向）。所以"用 calib2 重排 top-K"只适用于 2D 的切点/树/流水线决策；凡涉及层数或 2.5D 通信收益的排序，以 lean 常数的方向为准（见 §28）。

**补记（2026-11-28，常数校准 + cost_dag 审查修正后，§30/§31）**：8×8 n=512 的提取 vs 枚举（calib2）重算：plaw 7,800 vs 7,927（snake 6,526 平）、elem 12,105 vs 12,133（snake 平）、eband 1,838 vs 1,835（snake 1,236 vs 937 输）。DP 代理与 calib2 现在只差 1–4%（SEG 语义统一后）。

### 19.2 按 19.1 实现的抽取：`spmv_extract.py`（2026-11-27 下午）

`candidates(A, h, w, N)` 在恒等式闭包上做 DP 抽取（不再枚举五轴），`calib2_of` 用 calib2 重排，`spmv_extract.py --pattern` 与 `search spmv` 的 12 点枚举对比。

**实现要点**
- 候选切点集：`cut_candidates`，uniform 与 equal-nnz 的 k、2k、4k 切点之并，封顶 28 点/维。
- DP 状态 (列区间, PE 列矩形)，代价向量按 8 个 PE 行、比较取 max；叶子 = 一个 PE 上的一段列区间，内部 xp ∈ {1,2,4} 串行分段，每段 `max(上一段完成, 本段 x 落地) + SEG + tile_cycles`；格式按 `tile_stats` 的 argmin（和 `choose_formats("auto")` 同一规则，开始只用 csr/coo 公式时 eband 上抽出来的设计比枚举差 36%，换成真实 argmin 后差 8%）。
- **归约代价照 cost_dag 的 stream_fuse 定价**，这是和 19.1 设想最大的不同：本地算出的部分和发出去要付 `TASK+HOP+跳数+LINK_W·词数+TASK`，而一个本身是融合和的部分和是直通流式转发——词数项在每条转发链路上抵消，加法融合进接收任务（`max(本地完成, 到达)+TASK`）且不付 SEG。没有这一条时 DP 把 chain 定价为 2,158 而 calib2 给 1,324（同一设计），加上之后 DP 给 1,212；这解释了为什么 calib2 偏爱 chain——一条链路只花 2·TASK+HOP+跳数 ≈ 16 周期，不是一次向量加法加一次等待。
- 残差：DP 仍然低估 xp（DP 认为 xp=2 比 xp=1 贵 22，calib2 认为便宜 81），且没有争用。所以 top-K 不是 k-best DP，而是扰动常数（SEG ×0.5/1/2，LINK_W ×1/2，xp 允许集 {1},{1,2},{1,2,4}）下的最优解之并，再加上 DP 切点配两种规范树（chain/binary，xp 1/2）；去重后 10–22 个候选，calib2 全部算一遍（8×8、n=512 约 80 s）。

**结果**（8×8、n=512、N=1；"抽取"= 候选集里 calib2 最小，"枚举"= `search spmv` 12 点里 calib2 最小；同一重排后的矩阵）：

| 矩阵 | 重排 | 抽取 calib2 | 枚举 calib2 | 抽取出的设计 |
|---|---|---|---|---|
| plaw:12 | none | **1,465** | 1,669 | nnz 行切、不等列切 [0,47,117,192,253,320,396,464,512]、混合树 |
| plaw:12 | nnzsnake | **1,319** | 1,324 | 列切 [0,45,117,176,241,304,373,447,512] |
| elem:0.05 | none | 2,620 | 2,620 | 同枚举（uniform、binary） |
| elem:0.05 | nnzsnake | 2,186 | 2,186 | 同枚举 |
| eband:3 | none | **1,174** | 1,243 | |
| eband:3 | nnzsnake | 856 | **790** | 代理模型在 dia 瓦片 + 不等切上排序错 |

读法：幂律矩阵上抽取赢 12% / 0.4%，均匀随机持平，带状一赢一输（−6% / +8%）。输的那个是代理模型的错（calib2 对候选集里的点重排后还是比枚举的 790 差，说明好点根本没进候选集），不是闭包缺这个点——枚举的 790 就在闭包里（§19 证过）。实践上两者并集是最终候选（都便宜）；研究上这一行说明代理模型在 dia 格式和不等切组合上还要校准。

**没做**：stationary=X（转置后调同一个抽取器）、同一 PE 持有不相邻区间、2-D PE 矩形、k-best DP。regress 加了一个 4×4 n=128 的抽取阶段（12 候选全部通过 verify+numpy，2.5 s）。


## 20. 指标语句前端（`tensor_stmt.py`，设计文档 docs/sparse_unified_design.md 的 A 步，2026-11-27 下午）

一条语句 + 切点 + 块坐标 + 归约实现方式 → 块 DAG → `blockdag.schedule` 推通信。通信不再由构造器写死：operand 的 home 不在 op 的 PE 上就沿行/列 cast，归约指标跨 PE 的部分和由树的 add op 送到持有者——这两条都是 `schedule()` 原来就有的 owner-computes 推导，前端只提供 home。

```
Stmt("y[i] += A[i,j] * x[j]")                      # 也可 C[i,k] += A[i,j]*B[j,k]（SpMM / GEMM）
cuts   = {"i": rbnd, "j": jcuts}                   # 每个指标的块边界（数据相关，§19.1）
coords = {"A": ("i","j/g"), "x": (0,"j/g"), "P": ("i","j/g"), "y": ("i",0)}   # 块坐标；"j/g" = j 的组（xp 的段共享一个 PE 列，段名加后缀 A1/x1）
reduce = {"j": {"group": [...], "tree": chain|binary|嵌套元组, "partial": "P"}}  # 归约指标怎么实现：分组串行累加 + 树；group="all" = 本地归约（SUMMA 形）
formats= {"A": "auto"}; sparse = {"A": A, "x": X}  # 稀疏 operand 的块按 nnz 剪枝（prune 的通用版）、格式按瓦片 argmin、词数按打包大小
```

**回归**（`python tensor_stmt.py`，进 regress）：11 个点与手写构造器**逐项相同**（步数、op 数、calib2 一字不差，numpy 误差同）——SpMV/SpMM 各 5 个（chain、binary、xp=2 + nnz 切、按列不同 xp [1,2,1,4,1,1,2,1]、显式树 `((0 1) ((2 3) (4 (5 (6 7)))))`），以及稠密 GEMM 4×4 nb=8（`gemm_dag` + cyclic，512 op，calib2 33,762）。GEMV 就是 A 稠密的同一条语句（`default_kernels` 给 `gemv_add`），没有和 `gen_gemv_tree` 的手写数据流比——那是另一个 carrier。

**手写构造器做不到、语句一行就有的**：同一条 `C[i,k] += A[i,j]*B[j,k]` 换坐标就是另一种"谁驻留"。plaw:12、n=512、N=64、8×8：

| 映射 | 坐标 | ops | 步 | calib2 |
|---|---|---|---|---|
| A 驻留，B 沿列 cast，部分和沿行归约（我们的 spmm） | A(i,j/g) B(0,j/g) P(i,j/g) | 120 | 7 | 33,129 |
| C 驻留，A 沿行 cast、B 沿列 cast（SUMMA 形，Shah et al. 的"A 流过"） | A(i,j) B(j,k) C(i,k)，j 本地归约 | 512 | 16 | **18,956** |

N 大时把 A 流出去比把 B 流进来便宜——这是 §19 里只在 e-graph 证过可推导的 stationary 维度，现在 DAG 层能生成了（模型值，两种都过 verify 和 numpy，1.5e-05 / 1.7e-05）。

**限制**：每条语句一个归约指标（嵌套归约 = C 步）；`default_kernels` 是查表（D 步换生成器）；2.5D 的层放置仍走 `layering`；stencil 与分解类前端不变。

## 21. B 步：SDDMM 与块级 SpGEMM 只写语句（`tensor_stmt.sddmm_demo / spgemm_demo`，2026-11-27 下午）

没有新构造器，两条语句：

- **SDDMM** `C[i,j] += A[i,k] * B[j,k] * S[i,j]`——输出模式 S 是一个**掩码 operand**，不是特殊语法；S 的块全零就不生成 op，所以"输出侧剪枝"是 operand 剪枝的推论。内核名 `sddmm_<S 的格式>`，代价 = S 瓦片 nnz × (SDDMM_SETUP_PER_NZ 8 + kb × 1)（占位常数）。
- **块级 SpGEMM** `C[i,k] += A[i,j] * B[j,k]`，A、B 都标 `formats="auto"`——只有两块都非零才生成 op，即 DAG 静态算出 C 的块模式 S_A·S_B；C 块是有界稠密累加器。内核名 `spgemm_<fA>_<fB>`，代价 = Σ_{A 非零 (r,c)} B 瓦片第 c 行 nnz × SPGEMM_PER_MAC 8（占位）。

numpy 语义不再逐内核手写：`build()` 从语句推出 einsum 下标（瓦片按自己的指标顺序存，与坐标无关），`run_numpy` 多了一个 `S.stmt_ops` 钩子。回归的 11 个点在这个通用语义下 calib2 仍逐项相同（GEMM 的 numpy 误差从 9.5e-06 变 7.6e-06，是 einsum 的累加顺序）。

**结果**（8×8、n=512、calib2 占位常数、numpy 验证）：

| 语句 | 矩阵 / 映射 | ops（剪掉） | 步 | calib2 | err |
|---|---|---|---|---|---|
| SDDMM, K=64 | plaw:12 模式；A 从 (i,0) 沿行 cast，B 从 (0,j) 沿列 cast | 64 (0) | 2 | 26,884 | 5.7e-06 |
| SDDMM, K=64 | 同上，B 放 (j,0)：先沿行到锚点再下列（中继） | 64 (0) | 2 | 26,949 | 5.7e-06 |
| SpGEMM | plaw:12 × plaw:12（seed 0, 3），uniform 切 | 512 (0) | 16 | 18,196 | 5.7e-06 |
| SpGEMM | 同上，i、k 按 nnz 切 | 512 (0) | 16 | **14,708** | 5.7e-06 |
| SpGEMM | eband:3 × eband:3（块三对角），uniform | 62 (84) | 6 | 24,387 | 9.5e-07 |
| SpGEMM | 同上，nnz 切 | 62 (84) | 6 | 24,572 | 9.5e-07 |

读法：幂律 SpGEMM 上 nnz 切 −19%；块三对角把 512 个块组合剪到 62 个 op、16 步变 6 步（代价绝对值高是占位常数把带状稠密瓦片的 MAC 数算得多，不能横向比）。SDDMM 的两种 B 放置只差 65 周期——K=64 时 B 块 4 KB 的中继开销在模型里很小，这是模型的说法，不是硬件的。

**还不能做的**：这两条语句没有瓦片内核（`localgen` 里没有 sddmm/spgemm），所以只到调度 + 代价 + numpy，**出不了包**；这正是 D 步（内核生成器）要补的。常数全是占位。

## 22. D 步：瓦片内核生成器 `kernelgen.py`（2026-11-27 下午）

`kernelgen.Spec(语句, 每个 operand 的格式, 输出格式)` 从**一个循环结构**生成三样必须一致的东西：`csl()`（CSL 函数文本）、`run()`（打包存储上的 numpy 语义，执行器 opcode 40）、`cycles()`（代价公式）。执行器验证的内核就是 carrier 跑的内核——这是手写 `localgen.csr_kernels` 做不到的保证（手写内核的 numpy 语义是在 `interp_numpy` 里**另写一遍**的）。

**循环结构（唯一的算法）**：driver = 第一个稀疏 operand，按格式遍历非零（csr：行循环 + rowptr 区间；coo：非零循环），绑定它的两个指标和值；其余 operand：稠密的按已绑定指标寻址（行优先，行长 N 是运行时参数），最多一个自由稠密指标 d；二级 csr（SpGEMM 的 B[j,k]，j 已被 A 绑定）遍历它的一行再绑定一个指标。输出：稠密，或 `pattern`（按 driver 非零顺序存值——SDDMM 的 C 瓦片就是 nnz 个词）。体：d 在输出里 → 一条长度 N 的 `@fmacs`（SpMM）；d 只在输入里（被归约）→ 标量点积循环（SDDMM）；否则标量 fma。ell/dia 仍用手写核（还不是 driver 格式）。

**接线**：opcode `STMT=40`（a1 = 内核 id，a2 = 输出偏移，a3–a5 = 输入偏移，a6 = N，**N 按 op 给**——nnz 切块后每个输出瓦片行长不同，第一版用全局 N 时 SpGEMM 错 31.9，改成 `S.stmt_n_of[块]` 后对）；`localgen.kernel_library(stmt_kernels=)` 把生成的 fn + `stmt_dispatch` 加进 carrier；`emit_df_unrolled` 直接调函数名；`interp_numpy.STMT_KERNELS` 从包里的 `stmt_kernels.json` 重建 Spec（检查器可以在另一个进程跑）。`tensor_stmt.build(generated=True)` 按 (语句, 格式元组) 去重生成 Spec，op 名 = Spec 名；`pattern` 输出的词数 = 模式瓦片 nnz，期望存储按非零顺序打包（`S.pack_expect`）。

**验证**（`python kernelgen.py`，6 个 (语句, 格式) 在 16×24 瓦片上打包存储 numpy vs 参考）：spmv csr/coo 4.8e-07、spmm csr/coo N=8 9.5e-07、sddmm csr K=8 4.8e-07、spgemm csr·csr N=12 2.4e-07。生成的 spmm coo 核与手写 `spmm_coo` 逐行同构。

**包**（8×8、n=512、plaw:12，全部过指令级执行器和 lint，进 batch 2 第 22 项）：

| 包 | 内核 | ops | 步 | calib2 | gen 时模型 (relay) | 执行器 err |
|---|---|---|---|---|---|---|
| `stmt_spmv_8x8_512_plaw12_binary_nnz` | `k_yAx_coo_dense` | 120 | 7 | 1,706 | 1,004 | 3.8e-06 |
| `spmv_auto_8x8_512_plaw12_binary_nnz`（手写内核对照，同一调度） | `spmv_coo` | 120 | 7 | 1,706 | 1,004 | 2.9e-06 |
| `stmt_spmm_8x8_512_plaw12_N8_chain_xp2` | `k_CAB_coo_dense` | 184 | 16 | 4,494 | 12,162 | 1.5e-05 |
| `stmt_sddmm_8x8_512_plaw12_K64` | `k_CABS_dense_dense_csr_p` | 64 | 2 | 27,140 | 42,132 | 7.6e-06 |
| `stmt_spgemm_8x8_512_plaw12_nnz` | `k_CAB_csr_csr` | 512 | 16 | 16,666 | 272,670 | 5.7e-06 |

SpMV 的两个包模型值完全相同，只有内核文本不同：硬件上周期应相同，不同就是生成器的错——这是 D 步的硬件判据。SDDMM 和 SpGEMM 是**第一次有包**的语句。

**诚实的形态**：SDDMM 点积是标量循环（K=64 每个非零 64 次标量 fma），SpGEMM 全标量，没有争用模型；gen 时模型里 SDDMM/SpGEMM 的数只看硬件；`default_kernels` 查表仍在（`generated=False` 走手写核，回归用）。向量化点积（`@fmuls` 进 scratch + 归约）和 ell/dia 作为 driver 格式是生成器 v2。

## 23. E 步：格式作为 LLM 的提交物（`agent/prompts/format_api.md`、`agent/format_harness.py`、`agent/formats/sell.py`，2026-11-27 下午）

D 步之后，LLM 第 2 层的落点变得很小：一个 driver 格式 = `kernelgen.DriverFormat` 的子类，只写四个方法——`pack`（稠密瓦片 → f32 向量）、`csl_header`（从头部读常量）、`csl_loop`（把 body 包进遍历非零的循环，进 body 时定义 r、c、v、k）、`py_iter`（python 里同一遍历）。SpMV / SpMM / SDDMM / SpGEMM 的内核、执行器语义、代价公式全部由 `Spec` 从这四个方法派生，LLM 碰不到调度、路由、同步。

**裁判** `agent/format_harness.py`（六阶段，第一个失败处停）：load → roundtrip（五种瓦片 pack→py_iter 还原、k 是 0..stored−1 的排列）→ kernels（四条语句在打包存储上 vs numpy）→ csl（文本规则：不嵌套 fn、不遮蔽内建类型）→ package（4×4 SpMV 包，指令级执行器 + lint）→ cost（和 csr/coo/ell/dia 并排的模型代价，不判对错）。报告 `report.json`。

**提交物** `agent/formats/sell.py`：SELL-C（C=4，σ=1）。布局 `[nrows, nslices, slen[], base[], col[], val[]]`，切片内列优先。写的时候按契约走，第一次跑 harness 在 kernels 阶段失败——是 harness 的 bug（load 阶段没注册格式），不是提交物的；修后六阶段全过：往返 5/5，kernels spmv 4.8e-07 / spmm 9.5e-07 / sddmm 4.8e-07 / spgemm 2.4e-07，CSL 27 行，4×4 包执行器 1.9e-06、lint OK。

**代价表**（harness cost 阶段，256² 矩阵切 8×8 个 32² 瓦片，SpMV 模型周期之和，占位常数）：

| 矩阵 | csr | coo | ell | dia | **sell4** |
|---|---|---|---|---|---|
| elem:0.05 | 32,678 | 27,984 | 72,256 | 149,328 | 52,467 |
| plaw:12 | 30,599 | 25,608 | 180,672 | 138,312 | 105,636 |
| eband:3 | 15,276 | 14,240 | 24,768 | 7,056 | 20,022 |

模型说 sell4 在这三类矩阵上都输给 csr/coo——这是**提交者自己写的** `stored()` 估计（半个 ELL 填充）在说话；SELL-C 在 SIMD 机器上赢的是切片向量化，PE 上没有索引 gather 的 DSD，只剩填充上的省。这正是实验想要的结论形态：格式可以被提交、被验证、被定价、进硬件队列，而"值不值"由硬件说。

**包**：`stmt_spmv_8x8_512_plaw12_binary_nnz_{sell4,csr}` 与 §22 的 coo 包同一调度（RUN_ORDER 23），calib2 coo 1,706 / csr 1,911 / sell4 12,986，三包执行器 3.8e-06、lint OK。硬件上三者的差就是三种内核的真实每非零代价。

**还没做**：σ>1（切片内按行长排序——需要瓦片内行置换，输出要回置换，这碰到了 `Spec` 的 r 语义，属于契约扩展）；f16 值（是 dtype 轴，不是格式轴）；让一个真的 LLM 跑这条流程（现在是我按契约写的，`agent/loop.py` 还没接 format 任务）。

## 24. batch 2 的第一批 CS-3 结果与发射器修复（2026-11-27 下午；数据来自服务器端的阶段报告，账本 `results_hw.csv` / `role_mirror/results_fixed.csv` / `baselines/results/baselines_hw.csv` 尚未同步到这里）

**结果（CS-3 实测 cycles，服务器报告原文的数字）**

| 内核 | 官方手写 | 生成·展开最优 | 生成·role（+死锁修复） |
|---|---|---|---|
| cholesky n=64 | 32,595 | 68,444（taskproto） | 78,929 |
| cholesky n=128 | 173,476 | 200,746（taskproto） | 232,377 |
| cholesky n=256 | 981,359 | 链接失败（.bss） | **821,621（快 1.19×）** |
| LU n=128（role） | — | — | 243,015（err 2.4e-07） |
| GEMM n=128（role） | 144,952 | — | 209,952（**err 14.7 待核**） |
| GEMV 64×64 | 3,316（计算窗 1,639） | **392**（bine f16，D off） | — |

其它判定：H（DSD 外提）省 0.9–4.5%；S（穿透）省 0.6–2.4%；D（直接协议）chol 中性、GEMV −12%、stencil −4.8%；预取零收益；2.5D n=64 硅片判负（70,458 vs 2D 68,701，lean 常数判对、calib2 判错）；官方 hw≈sim（差 1.7–5.9%）。模型绝对值乐观 1.9–2.3×。

**根因与修复（这次 patch 做的）**
1. **role 协议死锁**（7/7 role chol/lu 8×8 挂 2 h）：`advance_fn` 的 pre-wait 返回后，恢复路径先 `clear_wait()` 消费掉 `pre_cur` 位，再 `(done_m & pre_cur) != pre_cur` 重新等待已消费的位 → 任何真实阻塞永久卡死。修复：`pre_waited` 标志，恢复时跳过重测（`compiler/emit_role.py`）。13 个 role 包重新生成（desc_store 不变，pe.csl 含 5 处 `pre_waited`）。服务器端用同一思路的补丁实测 6/6 通过，所以这个版本应与 `role_mirror/results_fixed.csv` 的包等价——**待对比**。python 镜像没抓到它，因为镜像把 pre-wait 抽象成"纯时序"，bug 在协议引擎控制流里；镜像的这一层抽象要补（未做）。
2. **tile1 家族 layout.csl 引用未声明的 `c0`**：单 PE 包没有颜色，`for cid in range(ncolors)` 一行都不生成，但队列参数仍写 `c0`。修复：至少声明 `c0`（`emit_interp.py`）；6 个 tile1 包重新生成。
3. **.bss 链接 OOM**：链接失败的包 store_words 5,120–5,504，通过的 3,008；`gen_lean` 在 store_words > 4,096 时打印 NOTE 建议改 role 载体（阈值是从这两组数之间取的，不是测出来的）。
4. **D 按内核类型开关**：`wc.py gen gemv / stencil` 默认 `--task-protocol`（D off），块 DAG 内核默认 D on；`--direct-protocol` 强制开。预取保留为选项（零收益，未删）。

**待办（需要服务器的数据）**：role_gemm err 14.7——我们的镜像（regress `check_role x13`）数值正确，硅片错，要 hw 输出 dump 才能定位（怀疑修复补丁在 gemm 的均匀流上跳过了保护槽位重绑的 pre-wait）；三份账本同步后做 §13/§17–23 的常数校准（SPMV/COO/SDDMM/SPGEMM 每非零、SEG、role 常数 +15%）。

## 25. role_gemm err 14.7：对 dump 剖析的回应（2026-11-27 下午）

服务器的剖析把 (b)（hw 后端 DSD 形式）排除、把 (a) 定位为"输入块在被读取期间被异步落地覆盖"。我在**生成器层面**做了它建议的槽位生命周期检查（`parametric.slot_lifetime_check`：接收落入的单元不得被同级尚未等待的 op / slot-send 读；预取的下一级接收不得与本级槽位重叠；同级内单元单调分配不重落），gemm / chol / lu nb=16 8×8 三个程序**全部 OK**。也就是说，按 desc 生成器的结构，(a) 的"槽位被覆盖"在静态上不成立：接收单元按级奇偶双缓冲、级内单调分配，ops 只在全部子步 wait 之后读本级槽位，slot-send 只读本级已等待的单元，drain 落 scratch 无人读。

那么剩下的候选是**队列层**而不是槽位层：kept receive 每个子步把低号队列重新绑到新颜色（gemm 8×8：1,024 个 PE-子步里 1,664 次换色；chol 811/2,816；lu 1,104/1,920）。SDK 文档（topic 16）只说"上一批数据完整收到后重用输入队列是安全的"，**没有说**"一个颜色还没有任何队列绑定时到达的 wavelet 会怎样"（[Topic 16](https://sdk.cerebras.net/csl/code-examples/tutorial-topic-16-queue-flush)，[WSE-3 builtins](https://sdk.cerebras.ai/csl/language/builtins_wse3)）。gemm 与 chol/lu 的区别正好在这：SUMMA 的发送方不被任何依赖拦住，第 l+1 级的 A 消息可以在接收方还没把队列换绑到该颜色之前就到达路由器；chol/lu 的发送方是算完面板才发，天然落后于接收方的换绑。这也解释非确定性（取决于发送方领先多少）、坏块集中在少数行、以及 A 行粒度的陈旧。预取版（非 v1）理论上让接收方先于 ops 换绑，但它只提前一个子步，领先量大于一个 ops 时长时仍然输。

**要硅片回答的一个具体问题**：错误的 C 行是"另一级的 A"还是"半截/垃圾"。对每个坏行 i，算残差 R = got − expected（8 词），检验是否存在某级 k' 使 R = (A_{i,k'} − A_{i,k})·B_{k,j}（dump 里 A、B 的初始值都有）。若是 → 换绑队列里残留/错投了别的颜色的 wavelet（队列层假说成立，且知道是哪一级）；若否 → 部分落地。为此加了三个小包：`role_gemm_2x2_32`、`role_gemm_1x8_64`、`role_gemm_8x8_64`（都过镜像和 lint），1×8 只有行广播，2×2 只有 4 种颜色——如果 1×8 也错，就是纯行颜色换绑问题；如果 2×2（颜色 ≤ 队列数）不错，就坐实"颜色多于队列时的换绑"。

**如果坐实，协议层的修法**（都没做）：(1) 颜色 ≤ 6 的 PE 静态绑定，永不换绑；(2) 发送方"信用"流控：一条线上的接收方全部换绑完成后发送方才发（一个 wavelet 的令牌，代价是每级一次往返延迟）；(3) 让 SUMMA 的发送方人为落后：发送第 l+1 级前等待本级所有接收方的 ops 完成的广播确认——本质同 (2)。(1) 对 8×8 不够（16 色），所以真正的候选是 (2)。

### 25.1 残差检验之后（2026-11-27 傍晚）

服务器的残差检验否定了"整条别的颜色的数据流错投"（392 个坏行对所有 (k,k') 的整洁替换零命中），肯定了**字粒度撕裂**：A 侧 96%、污染级集中在累加前中段、行内前缀/尾词模式——块核在 A 槽位被 DMA 顺序写入的途中读它。这和 §25 的静态检查**矛盾**：按 desc 生成器的结构，ops(l) 运行时本级接收都已等待完成、下一级接收落在另一奇偶的单元。两者必有一错，而且 v1（无预取）同病说明不是预取。能同时解释三件事（撕裂、A 侧、非确定）的只剩两类：(i) **完成位与数据落地不同步**——`din{q}` 在 DMA 写完之前触发（例如接收 DSD 长度短于消息、或微线程终止早于最后一个 wavelet 落地），于是 wait 过了、ops 开读、尾巴还在写；(ii) **发送侧**——SBUF_ROW 组装在上一条行消息的微线程还在读它时被覆盖（文档说微线程终止 = 数据已推入输出队列，若硬件实际是惰性读内存，就是这个）。(i) 会污染接收方自己的 C 行，(ii) 会污染整条线上接收方的 C 行；dump 里坏 PE 集中在 2–5 行，更像 (ii)（一条行线的多数接收方同时坏）。

**判别包**（都过镜像与 lint，进队列）：`--role-barrier` 变体——每个子步等待**全部**在飞微线程（`wait_mask = posted`），而不只是本子步的 kept receive + send：`role_gemm_8x8_128_barrier`、`_v1_barrier`、`role_gemm_2x2_32_barrier`、`role_gemm_1x8_64_barrier`。若 barrier 版全对而普通版错 → wait_mask 漏了某个在飞的东西（(i) 或 (ii) 中有一个未被等待的微线程，看 2×2 / 1×8 哪个对能分出 A 行线还是 B 列线）；若 barrier 版也错 → 写入者不在 `posted` 追踪之内（发送侧 SBUF 或硬件完成语义），下一步是让发送在原地（禁用 SBUF 组装、每块一条消息）再测。

## 26. 镜像的 DMA 时序层与 role 常数开销（2026-11-27 傍晚）

**镜像补层**（`compiler/check_role.py` 重写，`emit_role.pe_py` 模板加钩子）。原镜像把"接收 post 后立即开始写、wait 时完成"理想化成"数据在 wait 时落地"，而且 wait 不看掩码。现在：pe_role.py 的每个 wait / pre-wait 事件带上 CSL 的 `wmask_cur` / `pre_cur`（BARRIER 变体是 −1 = 全部），接收事件带队列位；一个接收从 post 起就在飞、消息一进 fabric 就落地写入、直到掩码覆盖它的 wait 才退役；发送从 post 起持续读源区域直到 out 位被等待。程序的每次访问（tile 核的操作数读写、发送组装的读与 SBUF 写）经 `HOOK` 报给驱动，检查：读在飞接收的区域 → RACE（撕裂读，gemm 的症状）；写在飞接收区域或在飞发送的源 → RACE；接收落在在飞发送的源上或两个 kept 接收重叠 → RACE；同一队列位在飞时再 post → RACE（在飞换绑）；等一个没 post 过的位 → HANG。drain 落 scratch 互相重叠不算。

**结果**：22 个 role 包（chol 64/128/256、lu 128、gemm 2×2/1×8/8×8 64/128、2.5D 64/128、各 v1 与 barrier 变体）**全部 0 race、数值 0.0**，只有"程序结束时 48–128 个 drain 从未被等待"的 note（最后一级的惰性 drain，落在 scratch，host 不读）。也就是说，按 CSL 自己的掩码，接收/发送/ops 的生命周期是自洽的——gemm 的撕裂不在"掩码漏了什么"里，剩下 §25.1 的 (ii) 发送侧 SBUF 与硬件完成语义，barrier 包裁决。镜像仍不建模的：`done_m` 位的消费（`clear_wait` 那个死锁属于这一层，要再加"协议引擎"镜像才能抓）。

**role 常数开销**（§24 的 +15%，n=64 ≈ 10k cycles ≈ 400 cycles/级）。读 pe.csl 找到的候选：`slot_off` 对每个外来操作数做 nkeep 项的线性查找（每项 3 次 desc 读 + 比较 ≈ 10 周期，nkeep ≤ 8），同级 ops 反复查同一块（trsm 的 L_kk、update 的 L_ik）；子步头部与收发描述每级 ~30 次 desc 读；advance_fn 的任务激活与 switch 派发。做了两件事：(1) `slot_off` 加 1 项缓存，每级失效，22 个包全部重生成（镜像 0 race、lint OK）；(2) `--role-profile` 变体：tsc 分 ops / protocol / idle 三桶，run.py 打印每 PE max/mean——`role_chol_8x8_64_prof`、`_128_prof` 进 batch 2 第 24 项。缓存省多少、剩下在哪，由这两个包回答；不猜。

## 27. 颜色环（ring switch）降低：实现与包（2026-11-27 晚）

`docs/color_ring_design.md` §5 的第 1–4 项做完，第 5 项（校准）未做。实现：`compiler/expand_df.py: expand_dataflow_ring / validate_ring`（每个多播 = 整线泛洪流，源 `rx RAMP → tx {两侧}`，线上其它 PE `rx 一侧 → tx {另一侧, RAMP}`，不需要的 PE drain 进 scratch；每条流关闭时总发 ADV，不做 elision），`ring_colors.RingFabric`（`fabric.SwitchFabric` 的子类：颜色专属一个轴，每 (颜色, 线) 是最多 4 个源的环，位置列表补齐到 4；`position_at`/`route_table` 按 `adv mod 4`），发射器规则（`emit_interp.program_df`：一个 PE 在某色上做源之前先等它在该色上的上一次接收——包括 drain；lookahead 不把这种发送提前），`check_package.py` 对带 `positions.json` 的包按环语义重放（`F.RING_SWITCH = True`），`gen_lean --mode ring`、`wc.py gen dag --mode ring`。一个 PE 全程听的颜色 > 6 时自动改用运行时队列池（REBIND，同 segments），cyclic 家族全程静态绑定（每 PE 每阶段 1 色）。

**包**（都过指令级执行器与 lint；`regen_ring.py` 走 interp 载体——与硅片验证过的 `out_trsm_8x8_switched` 同一条发射路径；`gen dag` 走 unrolled 载体）：

| 包 | 降低 | 颜色 | 程序长 | 执行器 | 对照 |
|---|---|---|---|---|---|
| `chol_8x8_64_ring` / `chol_8x8_64_seg` | ring / segments（interp 载体，`DF.chol_2d`） | 3（行 2 列 1）/ 9 | 47 / 42 | 9.5e-07 / 9.5e-07 | A/B |
| `chol_8x8_128_ring` / `chol_8x8_128_seg` | 同上 | 3 / 11 | 136 / 151 | 1.9e-06 / 1.9e-06 | A/B |
| `trsm_8x8_64_ring` / `trsm_8x8_64_seg` | 同上 | 4（行 2 列 2）/ 17 | 37 / 43 | 7.4e-09 / 7.4e-09 | A/B |
| `chol_generic_cyclic_8x8_128_tiles_ring` vs 已有 `chol_generic_cyclic_8x8_128_tiles` | ring / segments（unrolled 载体 + tile 核） | 3 / 17 | 125 / 122 | 5.7e-06 / — | 模型 106,797 vs 112,847 |
| `chol_mirror_band_8x8_128_tiles_ring` vs 新生成 `chol_mirror_band_8x8_128_tiles` | ring（12 色，动态队列池）/ segments 超预算退化成 relay（8 色） | 12 / 8 | 188 / 194 | 5.7e-06 / 5.7e-06 | 模型 98,655 vs 99,843；第 15 项的"对称折叠只有 relay 数"由这一对补上 |

模型值是 `gen dag` 写进 `model.json` 的 DAG 预测（lean 常数），ring 按 pass-through 计，ADV 的 0.5 周期和整线 drain 的额外接收**没有**进成本（第 5 项未做）——硅片数出来后再定这两个常数。regress 新增阶段 `ring-switch lowering`（chol n=64 ring + seg，`QUICK=1`）。

**硅片上要回答的**：(1) cyclic 家族 ring vs segments 同一载体的周期差（ADV + 整线 drain 的代价 vs 省掉 13–14 种颜色的换绑）；(2) mirror_band 第一次有穿透版（非 relay）的数：对 §15 的模型差（2D mirror_band 99,948 vs cyclic 108,722，calib2）硅片怎么说；(3) 12 色动态池在 ring 协议下是否出现 §25 那类换绑问题——ring 要求源在发前等完该色的上一次接收，这条规则本身就是 §25 里修法 (1)/(2) 的一个版本。

## 28. batch2 + batch2b 综合报告（服务器 2026-11-28 00:40，batch2b 10/49）的回应

来源：服务器的综合报告（`results_hw.csv` 38 包全部落账，`role_mirror/results_fixed.csv`，batch2b `results_v1/results_hw.csv` 进行中）。三条闭环结论与我们这边的对应：

**A1 role 死锁**：与 §24 第 1 条同一机制（`pre_waited`），服务器 6/6 通过，作者补丁版 9 个对照包在 batch2b 队列里。无新动作。

**A2 gemm 撕裂 = 接收落地层 +4 词错位，只在行、列两轴同时接收时出现**（2×2 静态槽位 26/26 错词全是数据流 +4 位置的值；1×8 纯行 0 撕裂；v1_barrier 仍错 13.16；四个变体 dump 两两互异）。这推翻 §25.1 的 (i)(ii) 两个候选，也解释 §26 镜像为何 0 race：镜像按 CSL 的掩码和我们对 DMA 的理解建模，这个错位在硬件里、在掩码之下。服务器的判决是不修 wait_mask、不改发送路径，短期用调度错峰两轴接收，根本上向 Cerebras 报最小复现。本次做了错峰：`parametric.STAGGER_AXES`（`wc.py gen role --stagger-axes`）让每个子步只有一个轴的消息（先行后列；原来"只带自己块的列消息"会和行消息打包进同一子步）。静态计数（`parametric.lower`，8×8 nb=8）：gemm 原来 512 个子步里 392 个同时有行、列接收，错峰后 0 个，代价是每 PE 子步数 8 → 16（每级多一次 wait）；chol 本来就是 0 个（三角依赖天然错峰，与报告"chol/lu 幸免"一致）。包：`role_gemm_2x2_32_stagger`、`role_gemm_8x8_64_stagger`、`role_gemm_8x8_128_stagger`（镜像 0.0 / 0 race，lint OK）。硅片上若三个都对 → 错峰是可用的缓解，gemm 的 role 数可以进 B3 表；若 2×2 仍错 → 触发条件不止"两轴并发"。

**A3 2.5D：lean 对、calib2 错**（n=64 硅片 2D 68,701 vs 2.5D 70,458；lean 同向 36,473 vs 36,858；calib2 反向 34,905 vs 30,533）。含义写进 §19.1：抽取器的 top-K 重排对**跨层/2.5D 决策**应信 lean 常数的方向；calib2 的 2.5D 通信收益项系统性高估。`spmv_extract.calib2_of` 不涉及层维（SpMV 2D），暂不改；`layering.py` 的候选排序加 lean 对照列是下一步（未做）。

**B2 开关净值**：H 常开（省 3.0%）、S 常开（省 2.4%）、D 按内核（chol ≈0，GEMV 害 12%，stencil 害 4.8%，已是 §24 第 4 条的默认）、预取零收益（可删，未删）。**模型绝对值**：稠密乐观 1.9–2.3×；稀疏首点 ~4×（`spmv_csr_8x8_512_d05_binary` 实测 12,383 vs 模型 3,136）。稀疏常数的校准等 §17–23 其余 15 包；只有一个点时不改 `SPMV_CYC_PER_NZ`。

**B3**：GEMV 64×64 官方 1,639（计算窗）/ WaferLLM 238.6 / 我方 392（bine f16，D off）；Cholesky n=256 821,621 vs 官方 981,359（快 1.19×）；n=64 / 128 慢 2.10× / 1.16×；LU role n=128 243,015（err 2.4e-07）。这些就是论文 §7 现在能写的硅片数。

**队列里与本次相关的包**：§27 的 9 个 ring 包、本节的 3 个 stagger 包，加进 `packages_hw.txt`（第 25、26 项）。

## 29. 两处不等数据就该改的设计（2026-11-28）

**1. 融合加法的计价键（`compiler/cost_dag.py`）。** `stream_fuse.fusions3` 的 `recvadd` 以**接收步** s0 为键，`cost_dag.simulate` 却用**加法所在步** si 去查，所以凡是加法比接收晚一步的调度（论文示例：步 1 发送、步 2 加法；所有 `tensor_stmt` 生成的链式归约都是这样），模型都按内存加法计价（每词 1 周期），而载体实际是融合进接收的 `@fadds`（只付一次任务投递）。改法：在 simulate 里把 recvadd 重新按加法自己的步建键（`fused_add_at`）。影响（`paper/example_numbers.py`，2×2 n=32 plaw:4）：SpMM N=4 均匀切 551 → 487，nnz 切 516 → 435；N=64 A-stationary 4,571 → 3,547（SUMMA 3,358 不变，仍赢）；SpMV 枚举 24 点全部下移，最优 370 → 359（nnz 切 chain），均匀 407 → 391，xp=2 400 → 380，nnzsnake 397 → 378，rcm 444 → 423；提取器最优 370 → 359，与枚举一致。关键路径换了 PE：以前是 PE(1,0)（427 到达 + 84 词加法），现在是 PE(0,0)：发 B0 投递 5 + 乘积 380 + 5 = 390，步 1 等待 40 → 430，融合加法投递 5 → 435；PE(1,0) 432。§19.2 里"DP 把 chain 定价 2,158 而 calib2 1,324"的那段历史记录解释的正是这个键的错位，现在两边一致。8×8 的搜索结果（§19–23 的 calib2 数）**没有重算**，留到稀疏常数校准时一起做。

**2. 层/2.5D 决策信 lean（`layering.RANK = "lean"`，`wc.py gen auto` 同）。** batch2b A3：硅片 chol n=64 2D 68,701 vs 2.5D(c=4, binary, shift (0,2)) 70,458；包级 lean 模型同向（36,473 vs 36,858），calib2 反向。`layering.py` 自己的 lean 列（`CD.simulate(S,10,1,30,HOP_PT=5,contention)`，不含瓦片核常数）对这两个候选也是同向：2D 34,085 vs 2.5D binary s02 34,151；calib2 32,517 vs 31,981 反向。所以候选表改按 lean 排序，calib2 保留在旁边。注意 lean 仍把 c=4 **chain** s02（32,282）排在 2D（34,085）前面，这是预测，硅片没测过 chain 版；`gen auto` 现在会选它。

## 30. batch2b 全量落账（49/49，服务器 2026-11-28 02:31）的回应

**E 稀疏裁决 → 稀疏常数校准（`experiments/fit_sparse.py`）。** 10 个 SpMV/SpMM 包各自重建调度，用 lean DAG 模型（model.json 的 `predicted_cycles` 口径）对瓦片常数做单因子二分拟合：csr 标量核 f* 5.2–5.3（d05 与 band3 两点一致，说明每非零项主导），coo 6.3–6.6，dia 向量核 1.6，csr 向量 SpMM 7.7（常数项不含 N），mix 7.6。据此改 `sparse.py`：`SPMV_CYC_PER_NZ` 7 → 36，`SPMV_COO_PER_NZ` 8 → 52，`SPMM_CYC_PER_NZ` 6 → 46，`SPMV_ROW` 4 → 20，`DIA_SETUP` 8 → 12.5，`DIA_VEC` 2 → 3.1。改后 10 包的模型/硅片比：csr d05 1.01、csr band3 1.04、dia 1.01、coo plaw12 均匀切 1.19、nnz 切 1.09、snake+nnz 1.03、spmm csr 1.03、mix 1.03；**xp=2 1.31、xp=4 1.33 仍低估**（两点不够拟合一个分段流水线的额外项，且 xp 的硅片判决本来就是输；枚举默认 xp=1 不变）。§21 的方向硅片对、模型现在也对：11,555 → 9,087 → 7,238 实测，模型 9,709 → 8,310 → 7,027。§18 dia 赢 csr 8.9× 实测，模型现在 8.6×（17,528 / 2,028）。

**常数变化的下游。** (1) 论文示例（2×2 n=32）：瓦片成本从 10/nnz 变成 50/nnz，SpMM N=4 nnz 切 1,955（均匀 2,207、snake 2,005），SUMMA 4,208 / N=64 6,758 vs 5,267——A-stationary 在两个 N 都赢，原来"N=64 反转"的说法没有了；SpMV：均匀 1,337、nnz 切 1,564、均匀+snake 1,235 最优，提取器（I4 作预处理）10 个候选最好 1,359。§3 文本和图 2 已按此改。(2) 8×8 n=512 提取 vs 枚举（calib2）：plaw 7,100 vs 7,742（snake 6,042 vs 6,434）提取赢；elem 11,730 vs 11,758、9,853 vs 9,853 平；eband 1,710 vs 1,661、1,168 vs 951 提取输（DP 代理对带状的 dia 瓦片定价偏差，同 §19.2 的旧结论）。§19–23 其它表里的 calib2 旧数没有重算。

**bug #9（kernelgen `.fabric_color`）**：根因是 `tensor_stmt.build_package` 把 `"hw"` 原样传给 `gen_lean`，没映射成 `"wse3-hw"`，六个 stmt 包全是 sim 方言（stmt_spmv 之所以能跑是服务器那边编译时的宽容）。已映射并重生成 6 个 stmt 包 + `experiments/paper_example/spmm_2x2_32_N4_nnz`，`fabric_color` 0 处、`HW_DIALECT` 在。

**bug #8（DSR 文件 16 上限）**：stencil_eq 家族的原因找到了：`tilegen._emit_hoisted` 给每个 (语句, operand) 一个函数级 DSD，9 点 update 核一次声明 18 个 DSD（`d1..d18`）。两处改：无循环依赖的 operand 改用每种 DSD 三个池化槽位（`tv0..2`/`tm0..2`），用前赋值；有循环依赖、只差常数偏移的 operand 共享一个 DSD 家族，成员在使用处 `@increment_dsd_offset(家族, Δ)`。9 点 2-D 核从 18 个降到 3 个，1-D 形式从 36 个名字降到 4 个。10 个 stencil 包全部重生成（执行器 0.0 / 3.6e-07 / 4.8e-07），库核（chol/gemm/trsm）文本的 DSD 数不变。**role-2.5D 两包的失败原因未定**：它们的 pe.csl 与能编译的 role_chol 共用同一套核，单函数最多 9 个 DSD（`pf_delta`）；需要 cslc 的报错原文才能定位——请把 `role_chol25d_c4_s02_8x8_64` 的编译日志发来。

**F**：n=256 赢官方有作者补丁版（813,996，1.206×）与我方修复版（821,621，1.19×）双重来源；论文 §7 用 813,996 / 1.206×。**G10** mirror_band 链接 OOM（.text/.bss）：§27 的 `chol_mirror_band_8x8_128_tiles_ring` 大概率同样链接不过，等日志。**H** stencil_col 10,564（T=10，~1,056/迭代）记入 §16。

## 31. 独立审查的五条发现（2026-11-28）与处理

| # | 发现 | 处理 |
|---|---|---|
| P1 | `check_package.py` / `check_role.py` 用 `max(err, x)` 汇总，NaN 被 `max(0.0, nan)=0.0` 吞掉，全 NaN 的存储会"通过" | 两处改为：形状不符或任一词非有限 → `inf`。全 NaN 现在报 `inf` 失败 |
| P1 | `tensor_stmt.build` 剪掉零块时连部分和块一起剪掉，归约树仍引用它：`spmv_from_stmt(2,2,eye(4),ones(4))` 报 "add reads ('P',0,1) which nothing produced"，全零矩阵同样 | 部分和/输出块总是作为零初始化输入存在（只剪乘法 op）。eye / zeros / 半零三例 numpy 结果 vs `A@x` 误差 0 |
| P2 | `cost_dag.simulate` 对多播的每个目的地分别占用路径链路，共享链路被计成多次传输（3 个目的地 = 3×） | 每条消息内按链路去重（`passed`），一条链路只占用一次；relay 与 cut-through 两支都改 |
| P2 | `SEG` 在到达前加到 `pe_free`，被通信延迟吞掉；提取器 DP 是到达后加，两个模型语义不同 | 统一为到达后：PE 本步第一个 op 的开始 = max(free, 输入就绪) + SEG；只收不算的 PE 在最后到达后加。DP 代理与 calib2 的差从 2–8% 降到 1–4% |
| P2 | `cut_candidates` 的 `cap - len(keep)` 可为 0（k=27 除零）；k=28 返回 129 点超过 cap | keep 独占预算时直接返回 keep；抽样步长取 ceil，候选数 ≤ cap。k=27 → 28 点，k=28 → 29 点（keep 本身 29） |

模型修正的下游：lean 对稠密包的预测下移约 6%（chol 8×8 n=64 36,473 → 34,085，硅片 68,444；n=128 112,847 → 106,797，硅片 200,746）——稠密差距仍是 ~2×，主要在瓦片核与 role/等待开销，不在通信项，稠密常数等 `_prof` 包再拟。稀疏常数按修正后的模型重拟（§30 的 f* 退到 1.0–1.26）：`SPMV_CYC_PER_NZ` 37.5、`SPMV_ROW` 21、`SPMM_CYC_PER_NZ` 54、`DIA_SETUP` 13.2、`DIA_VEC` 3.3（coo 52 不变）；10 包残差 0.95–1.07，xp 两包 1.23/1.26。拟合时三个 plaw12 包和 mix 包按它们硅片实际的格式（全 coo）重建，因为校准后的 `auto` 现在会选 csr。论文示例再次重算：SpMM nnz 切 2,259（均匀 2,591、snake 2,317、xp=2 2,269）、SUMMA 4,934 / N=64 7,484 vs 5,651；SpMV 均匀 1,459 = 提取器最优、nnz 1,669、snake 1,309 最优；瓦片 58/nnz。

### 31.1 第二轮审查（同日）

| # | 发现 | 处理 |
|---|---|---|
| P1 | 31 表第 2 条的修法把所有输出块都清零，`C += A B` 的用户初值被丢（A=I、B=1、C₀=5 期望 6 得 1） | `zero_init` 只含归约组 ≥1 的部分和；组 0 的部分和就是用户的输出块，`+=` 时保留调用方给的 `mats[out]`，`=` 语句才全部清零。验证：GEMM 2×2 C₀=5 → 全 6；两组归约的 SpMM 带初值 5 → 对 `A X + 5` 误差 9.5e-07 |
| P2 | SEG 修法把 `pe_free` 推到完整输入到达之后，流式核失去头部起算的重叠（传输 100 + 计算 100：SEG=0 得 100，SEG=40 得 240） | SEG 作为本步首个 op 的附加量加在各分支各自的起点上：流式分支起点仍是流头到达，加 SEG 后 end = max(start+work, tail)+TASK，重叠保留（同例现在 140） |
| P2 | 全零块的零初始化用 `(S.b, S.b)` 默认形状，索引前端 `S.b=1`，输出块形状错（4×4 全零 SpMV 每块应 2 个元素，得 `[[0.]]`） | 前端提供 `S.shape_of(blk)`（按切点的真实维度；部分和取输出的维度，组号是坐标不是维度），`make_initial_store.run_numpy` 优先用它。验证：全零 SpMV 输出块 `(2,)` |

模型数字：SEG 流式修正对无流式核的调度无影响（论文示例三值不变：2,259 / 1,459 / 1,309）。regress 17/17。

## 32. batch 3 第一批结论（服务器 2026-11-28 15:47）

**B4 展开载体 GEMM（结案）**：`gemm_generic_cyclic_8x8_64_tiles` n=64 数值正确，25,173 周期，两遍逐周期相同；官方手写 28,582 → **快 1.14×**（WaferLLM f16 6,044 仍快我们 4.2×，论文里要并列写）。推论：GEMM 在 n=64 就越过官方线（chol 要 n=256）；展开载体没有两轴并发 fabin 而全对，坐实 barrier 判决"触发条件 = 行列两轴并发接收"。n=128 包 `.bss` 链接 OOM（bug #3 家族），对 WaferLLM n=128 的比较仍缺——等 `role_gemm_8x8_128_stagger`。

**B1 稀疏外部基线**（订正版：同矩阵、同 f32、同 8×8、片上计时窗；HLRS cerebras-spmv `resident` loop=20 稳态两次，我方 batch2b 单次）：plaw12（6,367 nnz）我方 7,238（`spmv_auto_8x8_512_plaw12_binary_snake_nnz`，coo+snake+nnz 切）vs HLRS 9,321 / 9,403 → **我方快 1.29×**；d05（13,478 nnz）我方 12,383（`spmv_csr_8x8_512_d05_binary`）vs HLRS 11,879 / 11,879 → **HLRS 快 1.04×**。结论随矩阵结构翻转：不均匀矩阵归约树 + nnz 均衡赢，均匀矩阵 HLRS 的东西向 resident 归约略优。稀疏包运行间抖动在补测（我方两包各 3 遍）；HLRS plaw12 两次差 0.9%。展开 GEMM n=64 的 lean 模型 16,387 对实测 25,173（乐观 1.54×）。CereSpMM（fp16 SpMM，`baselines/community/CereSpMM/` @ a0b420c）对我方 `spmm_csr_8x8_512_d05_N8_binary` 21,618（f32 N=8）跨精度参考，构建中；官方 hypersparse 真机需 3 处适配补丁，进行中。

**已核对**：服务器的订正版确认 CereSpMM 代码在库里、d05 的 11,879 是 HLRS 的数而非我方。

## 33. 稠密模型 2× 乐观偏差的分解（2026-11-30；`experiments/model_breakdown.py`，`cost_dag.simulate(stats=)`）

对每个有硅片数的稠密包重建调度，用 lean DAG 模型按 PE 分桶（瓦片核 work / 任务投递 task / 发送投递 posts / 等待 idle），看最后完成的那个 PE：

| 包（硅片数来源） | 硅片 | 模型 | 硅片/模型 | 末 PE work | 末 PE 非 work | work 占比 |
|---|---|---|---|---|---|---|
| chol n=64 展开（§24） | 68,444 | 34,085 | 2.01 | 14,619 | 19,466 | 43% |
| chol n=128 展开（§24） | 200,746 | 106,797 | 1.88 | 58,765 | 48,032 | 55% |
| chol n=64 2.5D c=4（§28 A3） | 70,458 | 34,151 | 2.06 | 8,744 | 25,407 | 26% |
| gemm n=64 展开（§32 B4） | 25,173 | 16,387 | 1.54 | 15,161 | 1,226 | 93% |
| chol n=64 role（§28） | 78,048 | 34,085 | 2.29 | 同上 | 同上 | |
| chol n=128 role | 230,814 | 106,797 | 2.16 | | | |
| chol n=256 role（§30 F） | 813,996 | 429,105 | 1.90 | 296,280 | 132,825 | 69% |
| lu n=128 role | 241,546 | 114,474 | 2.11 | 72,109 | 42,365 | 63% |

**两个因子，不是一个。** gemm n=64 在模型里 93% 是瓦片核，几乎没有等待，硅片 1.54×，所以**瓦片核本身就慢 ~1.5×**（tilegen 的成本公式乐观）。把 5 个展开/首次 role 点按 硅片 ≈ α·work + β·非work 做两因子拟合：α = 1.55（瓦片核），β = 2.40（等待 + 任务投递），rms 对数误差 0.066（chol64 69,379 / chol128 206,363 / 2.5D 74,530 / gemm 26,442 / lu 213,444）。只把瓦片核乘 1.55、常数仍用 lean（HOP 10 / TASK 30 / SEG 0）时，chol 与 lu 仍只到硅片的 0.72–0.81，gemm 0.98：**剩下的 20–28% 在等待/通信项**，非 work 要乘 2.4 才对上。lean 常数来自 GEMV 的拟合（消息少、每级一次等待），对每级都有行列广播与等待的块递推偏小；在瓦片 ×1.55 之上对 (SEG, HOP, TASK) 做格点，最好的组合是 SEG 200 / TASK 200（HOP 10–200 不敏感），5 点 0.86–1.23（gemm 被高估 1.23，因为它每级等待少）。5 个点分不开"每条消息 TASK"和"每次等待 SEG"，这正是 A2 prof 包（tsc 分 ops / protocol / idle 三桶）要回答的。

**role 载体再乘 1.14–1.15**（78,048 / 68,444，230,814 / 200,746），与 §26 的 +15% 一致，n 不变。

**结论与动作。** (1) 瓦片核常数：等 `tile1_*` 六个单 PE 包的硅片数（batch2 清单里有，数未同步到这边），直接给 chol/trsm/syrk/gemm/lu 各自的因子，再改 `tilegen.cost`；gemm 单独一点已给 1.58。(2) 等待/协议常数：等 `role_chol_8x8_{64,128}_prof`，按 protocol 桶定 SEG、按 idle 桶定 HOP/TASK；在此之前论文里稠密模型只报相对排序（2.5D、载体、开关的方向全部判对），绝对值标"乐观 2×，分解见本节"。(3) 这次没有改任何常数：5 个点、两个未分离的因子，改了就是过拟合。

## 34. batch 3 终报（服务器 2026-11-29）的落账与订正（2026-11-30）

- 噪声：我方两个稀疏包各 3 遍逐周期相同（7,238 ×3、12,383 ×3），展开 GEMM 两遍相同。生成程序的运行间抖动为 0；噪声下界只剩基线自己的（HLRS plaw12 0.9%）。B2 判决规则里"差距 > 运行间噪声"因此由基线的 0.9% 和官方 hw≈sim 的 1.7–5.9% 取大者。
- CereSpMM（fp16 SpMM，BCSR/SA-BB）d05 N=8：~104,416（bcast 2,944 + compute 94,632 + reduce 6,840，compute 取关键路径 PE(7,7)），我方 `spmm_csr_8x8_512_d05_N8_binary` 21,618（f32）。两处口径必须一起写：精度不同；N=8 远低于 CereSpMM 摊销 B 广播的设计点。论文里不写倍数，写"在我方的 N=8 测点上我方核更省，CereSpMM 的大 N 区间未测"。要让这一对有意义，补一对同 N 的包：N=32（我方 `spmm_csr_8x8_512_d05_N32_binary`，B 每 PE 64×32=2,048 词，.bss 够；CereSpMM Nt=32），进 RUN_QUEUE §4。
- 官方 spmv-hypersparse：5 处补丁后编译与 host 预处理通过，runtime create 仍 502（appliance 1.20.2 与其编译路径不兼容）。标阻塞，论文里 f32 外部 SpMV 对照由 HLRS 承担，脚注说明官方包在该集群上不可运行。
- 报告里的笔误：plaw12 "快 1.29%" 应为 1.29×。
- CereSpMM 三处移植补丁（去 `comptime_struct` 注解、补造 out.json、TSC 读回按实际网格）可以给作者；它是公开仓库，补丁随 `baselines/SOURCES.txt` 记录，分发前看它的 LICENSE。
- d05 上 HLRS 快 4%：我方只跑过 csr 均匀切。搜索在 d05 上会不会选别的点（nnz 切 / snake）未测；生成一个 `spmv_auto_8x8_512_d05_binary_snake_nnz` 进队列，一包回答。

## 35. 补齐外部对照的口径（2026-11-30；`experiments/batch4/`）

规则（Xulu 11-30）：论文里不写"未测"，缺的口径补实验。batch4 是自包含的待跑目录（55 包 + 基线命令 + 判决）。本次新增：
- **f16 瓦片核包**：`localgen.kernel_library(dtype="f16")` 早就把 f32 内核文本替换成 f16 内建（GEMV 用过），tilegen / kernelgen 的内核也走同一条路，所以 `wc.py gen dag --dtype f16` 直接出 GEMM f16 包；`sparse.build_spmv` 与 `wc.py gen spmv` 补了 `dtype` 透传后 SpMM f16 包也直接出。打包的稀疏索引以 f16 存，n=512 以内精确。包：`gemm_generic_cyclic_8x8_{64,128}_tiles_f16`（n=128 的 store 4,352 词 = 8.7 KB，f32 的 n=128 在 17 KB 链接失败，f16 预计能链接）、`spmm_csr_8x8_512_{d05,plaw12}_N{8,16}_binary_f16`。f16 包的判错改用相对误差。
- **GEMV 的差距归因**：WaferLLM 的两级树就是 `reduce_tree.twolevel`（batch1 v1 载体上测过 476，WAIT-all 协议）。现在在 batch2 bine 392 的同一载体与协议（taskproto）上生成 `gemv_twolevel2_8x8_64_f16_taskproto` 与 `gemv_kary3_...`；它们与 238.6 的距离就是载体协议的代价，与 392 的距离就是树选择的代价。
- 同 N 的 SpMM（N=16/32）与 d05 搜索点见 §34。
- 提醒：§1 表里已有的 **MeshGEMM 结构专用发射器**的数（8×8 f16 n=64 6,217 vs WaferLLM 6,043；n=128 18,534 vs 19,032；256×256 PE 4096³ 592,243 vs 607,121；3D c=4 425,994）是 col1/col3 时期的硅片数，论文 §7.1 的 GEMM 行应并列给出"专用结构"与"通用路径"两列，而不是只报通用路径的 25,173。

## 36. batch4 判决的落账与发射器修复（2026-12-01；`experiments/batch4b/`）

**结果**：G1 成立（提取 5,903 vs 枚举 6,688，−11.7%；plaw24 11,204 vs 11,846，−5.4%；三遍零噪声；模型 −10.4% / −7.7%）。G2 错峰三包全正确（2×2 54,573；8×8 n=64 31,191；n=128 218,569，对官方 144,952 慢 1.51×）。G3 tile1 六包零噪声，单 PE chol n8 3,534 对模型 1,383（2.6×）、n16 10,479 / 10,823（H 省 3.2%）、lu n16 9,356；prof 分桶 n=64 ops 7,542 / protocol 5,647 / idle 30,080（均值），n=128 40,718 / 13,216 / 139,741：**idle 主导，协议小**。G4 d05 搜索点 10,823 反超 HLRS 11,879（1.10×）；同 N SpMM d05 N16 28,252 / N32 41,816，plaw12 N16 23,251 / N32 34,317。G5–G8 失败。

**失败原因与修法**（代码）：
1. `emit_role` 的 TSC 累加用了 Zig 回绕算符 `-%` `+%`，appliance 的 cslc 词法器不认 → 换成 `-` `+`；`csl_lint` L12 禁止。
2. 每个包整库发射全部内核家族并对全部 opcode 建 dispatch；ring/seg 路径裁了库没裁 dispatch → `localgen.prune_library`（从 dispatch 可达的函数闭包，连带丢弃无引用的文件级 DSD）、`emit_interp` 只对程序实际含有的 opcode 发 dispatch case，op 38/39 的 `view_dsd` 只在有 view 几何时发射。效果：chol 包 14 个函数（原 30+），sddmm n=512 代码 235 → 42 行。
3. 资源预算只在硅片上被检查 → `csl_lint` 加 L9（每函数活跃 DSD 估计：函数级在循环内被读的 DSD + 循环副本 + 3）、L10（每 PE 内存 = store + 数组 + 参数数组 + 语句行 × 56 B，> 44 KB 失败，> 34 KB 警告）、L12；`wc.py gen` 打包时运行；`tests/regress.py` 新增一阶段"lint predicts link failures x6"。校准：batch2 六个链接失败包（chol_25d n=128 relay、两个 mirror_band、line_gemm_1x8_n64_relay、sddmm、spgemm）全部 L10 命中，batch3 的 gemm n=128 unrolled 命中，所有跑通的包无误报。
4. `stencil_eq.py` 加 `--halo views|strips`、`--form 2d|1d`，A/B 变体不再靠改源码。

**仍未定位**：SS≤16 的触发点。文件级 DSD 数不是原因（跑通的 stencil5 有 25 个），失败内核的活跃 DSD 也只有 3–8 个；需要 cslc 报错的函数与行号。ring/seg 的 `.bss` OOM 也不在内存估算里（4.7 KB + 213 行），需要链接器 size 输出。两者都可能被第 2 项顺带修掉（stencil 包原来带着 `matvec` 的文件级 `@get_dsr` 显式 DSR 占用）。

**对论文的影响**：§33 的两因子拟合作废一半：瓦片核确实慢 2.3–2.6×（tile1 实测），但等待项的来源是负载不均与同步（idle 占 PE 时间 70% 上下），不是协议（13%）。`cost_dag` 的等待项改按 idle 校准，`tilegen.cost` 乘 tile1 的因子；§7.4、§7.6 的草稿值按本节替换。


## 37. batch5：SS≤16 的修法、同精度包、规模点（2026-12-01）

综合报告（2026-12-01）后仍开放的三件事和这边的处理。

1. **SS≤16（G5 十个方程 stencil、G8 role 2.5D）**。batch4b 的裁剪没解决，报告判断根因在内核 DSD 逻辑。看 batch4b 的 `heateq9pt_8x8_t8_T10/pe_class0.csl`：一个更新函数 `tile_heateq9pt_update0_8x8` 直线代码里有 29 个 DSD 表达式（`@increment_dsd_offset` 等），grayscott 的 75 个，swe 的 27 个；活跃变量只有三个池化槽（`tm0..2`，batch2b bug #8 的修法），所以后端数的不是变量而是表达式（每个 DSD 值一个 DSR）。能编的 stencil5 一个函数 17 个。修法在 `tilegen.emit`：一个函数发射文本里 DSD 表达式超过 `SPLIT_DSD_EXPRS = 12` 时，按顶层语句贪心分组，每组发射成 `fn tile_<name>_p<k>(同参数)`，主函数顺序调用；每个辅助函数从文件级基 DSD 和参数偏移重建自己的 DSD，值不变。`csl_tile_exec` 跟着支持多函数文本。结果：十个 stencil 包每函数 ≤ 10 个表达式，role 2.5D 的 `tile_chol` 19 → 12，regress 26/26。保留意见：batch2 能跑的 `role_chol_8x8_*` 的 `tile_chol` 也是 19 个，所以 2.5D 的 SS≤16 未必在瓦片内核，报错行仍要。
2. **同精度**：GEMM / SpMM / GEMV 的最强基线是 f16（WaferLLM、CereSpMM），batch4 G4b/G4c 的十个 f16 包报告里没有数，进 batch5 C 组；加了 SpMM f16 N=32 两包（CereSpMM 的设计点）。服务器侧补 CereSpMM Nt=16/32 与 plaw12 矩阵。
3. **规模点**：`role_chol_8x8_512`、`role_lu_8x8_256` 生成，进 batch5 D 组。

batch5 目录 `experiments/batch5/`（24 包 + README 的基线清单 + 要回传的编译器输出清单）。`PLACEHOLDER_VALUES.md` 的替换队列加上 batch4b 的首数：TRSM seg n=64 40,184、SDDMM n=256 166,126、块级 SpGEMM n=256 74,225、chol seg n=64 97,566（比展开 taskproto 68,444 慢 1.43×，段协议载体在 n=64 输给展开和 role 两种载体，进 §7.4）。


## 38. 归约树搜索通用化与 R13 双树（2026-12-01）

问题（Xulu）：`gemv_tree_search` 只给 GEMV 用；双树（MeshGEMV）在不在搜索空间里；其它通信模式呢。

1. **驱动通用化**。树的表示（`reduce_tree.Node`）和恒等式 R12（`reduce_egraph.py`）本来就是 GEMV、SpMV、2.5D/3D 跨层归约共用的，只有搜索驱动绑在 GEMV 的调度上。现在 `compiler/reduce_tree_search.search(P, cost_of_tree, B, exhaustive, local_iters, seed, splits)` 接调用方的代价回调；`gemv_tree_search.search` 是它的包装；`sparse.spmv_search(trees=("search",))` 用它在 PE 列上搜树（`wc.py search spmv --trees chain,binary,search`；`spmv_dag` 直接接受 `Node`，根必须在列 0，因为 P 的家在那里）。SpMV 每棵树要跑整张 SpMV 的模拟（约 0.1 s），所以 SpMV 侧只跑命名族加短退火，不穷举。结果：plaw12 nnzsnake/nnz/csr/xp=1 上搜索回到链（calib2 6,526，binary 6,666），和 batch2b 硅片上 chain 赢的判决一致，§7.3 可以写一句"共享的树搜索在 SpMV 上没有找到比链更好的点"。
2. **R13**。`sum(lo,hi) = cat(seg(lo,hi,0,2), seg(lo,hi,1,2))`，每段内再用 R12。`reduce_egraph.py` 的检查：双 bine 可导出，binary|chain 的混合切分可导出，同一段切两次被拒。`reduce_tree.SplitTree`（k 段，各一棵树，同时跑），`RT.double(t)` = t 与其镜像。`gemv_tree` 接受 SplitTree（块名 W0/W1、y0/y1，每段 Nt/k 词）。搜索：k=2 的候选是命名族的 double 与 same2，穷举对 8 点是全部 328,010 棵的 double，再退火（每次变异一段）。模型（lean 拟合）：n=64 单树最优 238 < 双树最优 256（双 bine 350）；n=512 双树最优 1,875 < 单树最优 bine 1,909 < 链 2,068。也就是模型说双树在大载荷才赢，和实测的差距形态一致（n=64 差距来自载体，n=512 我方链 1,984 对 WaferLLM 1,752）。
3. **发射器 bug（双树暴露）**。同一步、同一发送方、同一色上两条流（segment 0 的落地 recvadd 和 segment 1 的 addfwd）在接收方按种类顺序消费（recvadds 先于 addfwds），而发送方按 comm 顺序发，PE 4 把 y0 的载荷加进了 y1。修法：`expand.PEStep.rx_order` 记录每个子步接收的发送方顺序，`emit_interp.program_df` 按它发射。单树包的程序不变（regress 28/28，新增两阶段：double bine 包的 numpy 检查、R12+R13 e-graph 检查）。
4. **覆盖的通信模式**（答第三问）：链、任意括号化树、广播/多播、两列火车流式、环/段中继、跨层归约，原来就在；双树、k 树、reduce-scatter（各段到不同根）、recursive halving（= reduce-scatter 加一次多播）、分块流水树（xp 对树打开，未做），R13 之后在；交换机级集合（Tungsten fabric adder）是载体层原语，不是搜索空间的事。
5. 包：batch5 E 组三个 GEMV f16 包（n=64 double bine；n=512 bine 与 double 最优）。论文：§5 恒等式表加 I6 行与一句话，标题与正文的"five"改"six"（蓝色），图 1 底栏同改。


## 39. SS≤16 的真正根因与 DSD 形式的选择机制（2026-12-01，batch5 rev2）

batch5 rev1：A 组 10 个方程 stencil 包和 B 组 2 个 role 2.5D 包全部 SS≤16；服务器侧定位到根因是 **mem4d DSD 每个约占 4 个 DSR**，不是函数里的表达式数。§37 的拆函数砍错了轴，`SPLIT_DSD_EXPRS` 关掉。两处爆点：计算核一条 `@fmacs` 里 3~4 个 mem4d（strips/grayscott/swe），halo 接收段里 4 个并发的 4-D 视图 `@fmovs`（heateq 主与 1d）。

**我们原来怎么选的。** `localgen`（batch1）就知道这个预算：GEMM 外积形式 4 个 mem4d 在真机上爆，`outer` 只在模拟器上允许。`tilegen` 规则 0（§14）把任何矩形二重循环无条件发成 mem4d，只看指令数；halo 视图一律 mem4d。知识留在 localgen，没进 tilegen 和 lint。**别人怎么做的。** 本地 baselines 里：官方 v2.10 83 个 .csl 文件 35 个用 mem1d、2 个用 mem4d（都在 25-pt stencil 的通信缓冲，一条语句 ≤ 2 个 mem4d + 1 个 fabin）；WaferLLM 10 个文件 0 个 mem4d；13 个社区项目 146 个文件 0 个 mem4d（csl-pp 2/198、Belli 4/12、wse-stencil 2/5 例外，后者也是接收缓冲）。没有人把计算核写成 3 个 mem4d 的 `@fmacs`。

**现在的机制（Xulu 要求有一个专门的抉择机制）。** 和 localgen 一个模子：每条 2-D 语句的形式是预算下的选择。
1. `tilegen._choose_2d`：核的 2-D 语句共享池化槽（宽度 = 最宽语句的不同操作数数）和文件级基 DSD（每种 (行, 列, 步长) 一个），`4 × (槽 + 基) + 退回 1-D 的语句的 mem1d 槽与基 ≤ TILE_DSR_BUDGET = 14`；超了就把最宽的语句退回 1-D 行循环，直到满足。三操作数语句 `dst = a op b` 拆成 `dst = a; dst = dst op b`，两槽。修了一个 bug：`dst == src` 的操作数在池里占了两个槽（`@fmacs(tm1, tm1, tm2)` 之前还占着 tm0），所以 heateq 的核原来是 3 槽 + 1 基 = 4 个 mem4d。现在 heateq / grayscott / swe 每个核 2 槽 + 1 基 = 3 个 mem4d 对象，全部 2-D 形式保住（grayscott 的两条标量钳位循环不变）。
2. `emit_interp.VIEW_1D`：一行视图（1×C）是连续向量，一列视图（R×1）是带步长向量，都发成 mem1d；只有真矩形用 mem4d。9 点 stencil 的 halo 全是行、列、角，所以 halo 段里不再有 mem4d。真矩形视图在飞的数量由 `AsyncTracker` 限到 `MAX_VIEW4D_INFLIGHT = 2`，第三个要先等最早的。
3. `csl_lint` L9 重写：函数的 DSD 变量按种类计 DSR（mem4d 4，mem1d 1；循环里的家族副本不重复计；直线代码里的 mem1d 最多计 3，stencil5 的 17 个直线 mem1d 在 CS-3 上链接过），mem4d 对象 ≤ `MAX_MEM4D = 3` 是硬限（role_chol_8x8_256 的 tile_chol 3 个 mem4d + 4 个循环 mem1d = 16 链接过；role 2.5D 的 tile_add 4 个 mem4d = 16 失败，所以 16 的估计不能区分它们，对象数能）；展开载体的段函数按 `posted |= bit` / `wait_mask` 累计在飞传输，每个记 DSD + 1。校准：rev1 的 12 个失败包冻结在 `experiments/batch5/failed_ss16/`，全部被标出；batch2/3/4 能链接的包无一误报（regress 新增两阶段，30/30）。
4. 包：A 组 12 个（10 配置 + grayscott、swe 的 8×8 `_1d` A/B），B 组 2 个，均过执行器、selfcheck、lint。

常数 4 仍是从失败模式推的。精确标定的实验：单 PE 包，一条 `@fmacs` 里 1、2、3 个 mem4d 对象各一包，哪个编不过就是边界；放进下一批。


## 40. batch5 之后的设计改动与生成代码复查（2026-12-01，`experiments/batch6/`）

Xulu：先改设计，再统一跑；生成 CSL 后自己对照手写代码复查。

1. **内存可行性进搜索。** `blockdag.resource_estimate(S, b)`：数据 = 每 PE 曾驻留的块数 × 块词数（发射器的 store 槽不复用，所以精确），代码 = 每 PE (发送 + 接收 + 计算) × 3.4 行 + 60 行，预算同 lint（数据 + 行 × 56 B ≤ 44 KB）。校准：gemm n=128 b=8 cyclic 估 17.0 KB + 505 行 = 44.6 KB（真机链接失败，实际 17 KB + 507 行），chol n=128 估 11.8 KB + 308 行（链接过，实际 247 行）。`layering.evaluate` 带出 `mem_kb`、`fits`，`wc.py auto` 把不可行的排到最后、全不可行时只出 role。结果：GEMM n=128 b=16 可行（24.7 KB）并过 lint，进 batch6 M 组；Cholesky n=256 的展开候选全部不可行（b=8 114 KB、b=16 65 KB、b=32 67 KB），只有 role。
2. **稠密常数重拟合**（`experiments/fit_dense.py`，9 个硅片点：chol 64/128 展开、2.5D 64、gemm 64、chol role 64/128/256、lu role 128、trsm seg 64）：HOP=5、LINK_W=3、TASK=30、`cost_dag.TILE_SCALE`=2.0，rms 对数误差 0.17。lu role n=128 仍偏乐观（0.69×），gemm n=64 偏悲观（1.30×）。模型的末尾 PE 分桶 work 41–67%、idle 32–75%，和 prof 的每 PE 均值（ops 17–21%、idle 70%）不是同一口径，只能看方向。常数集 `cost_dag.SILICON`；排序用的 lean 不换，2D 对 2.5D 的 n=64 判决在新常数下方向不变。
3. **复查生成的 stencil 包对照官方 25-pt / Tungsten 手写核**，三处改：(a) `tilegen._emit_hoisted` 的池化槽在表达式不变时不再重建（累加器原来每条语句重建两次，9 项链 18 次多余的 `@increment_dsd_offset`）；(b) `localgen.kernel_library` 对只差名字与参数名的核共用函数体（乒乓两帧的 update0/update1）；(c) `AsyncTracker.conflicts` 对同一帧的两个二维视图按矩形判重叠（原来按包围跨度，一个 8×1 列视图跨 71 词，和所有行视图都"重叠"，于是每段只挂一个 halo 传输，8 个 halo 串成 8 次等待；手写 stencil 是一次全 post）。heat 8×8 的段数 15→11，代码 345→285 行。regress 30/30。
4. **DSR 标定包** `dsr_probe_{2,3,4}_mem4d`（`stencil_eq.py --app dsr2|dsr3|dsr4`，`--dsr-budget 0 --no-split3` 出第四个）。
5. **没做成**：role 16×16（n=512）卡在 `h + w ≤ 21` 的每源位置颜色方案；要改成按方向（E/W/N/S）加奇偶的 8 色方案，源向两侧各发一次，接收方按源的相对位置选色，这是 parametric/emit_role 的设计项（batch7）。主机流式顺延。


## 41. batch5 rev1 判决的回应：2-D 瓦片语句改为一维扫描（2026-12-01）

服务器的判决（`batch5` 报告，带 cslc 报错行）：根因是 mem4d_dsd 本身，一条语句里 3~4 个 mem4d 派生 DSD 就爆（role 2.5D 的 `tile_trsmrt` 在 `@fmovs(tm0, tm1)` 上爆，那里是 2 个槽加 1 个基 = 3 个 mem4d 对象），同一文件里的 mem1d 访问不爆；建议把 2-D 瓦片访问改成 mem1d。这推翻了 §39 的"≤ 3 个 mem4d 可行"的假设（batch2 的 `role_chol_8x8_256` 3 个 mem4d 链接过，可能是 cslc 版本变了，集群 12-01 升到了 1.20.2）。

做法：`tilegen.FLAT_2D`。一条 2-D 向量语句（规则 0 折叠的矩形双重循环）发成**一条 mem1d**，从矩形的第一个元素到最后一个元素，长度 (行−1)×行步长+列数，内步长 1；所有操作数用同一条基 DSD（`dsd_l78_s1` 之类）加各自偏移。块的行步长等于宽度时它恰好就是整块（role/DAG 的瓦片核，精确）。halo 帧里（行步长 10，列数 8）扫描多覆盖每行末尾的 2 个 halo 格，读到的是输入帧的 halo（有效值，或 rr 之类临时场的垃圾，但只影响 halo 格），写到的是输出帧的 halo 格，下一次 halo 交换或反射覆盖它们；`K.flat_halo = True` 由 stencil_eq 对 update 核声明，没有声明且行间有空隙的核保持 mem4d。CSL 文本执行器（`csl_tile_exec`）跑三个 app 的 update 核对 IR：内部格最大差 0.0，halo 格有 6–42 个不同，符合预期。代价是 (步长−列数)/步长 的额外元素工作（8/10 的瓦片是 20%），换掉一个占 4 个 DSR 的描述符种类。

结果：batch6 的 A（12）、B（2）、M（2）三组任何文件里 mem4d 为 0；DSR 探针三包保留 mem4d（它们就是测这个的）。regress 30/30。`-%` 的问题服务器查实：batch2 真机跑的包里没有 `-%`，我们本地的 batch2 副本是后来带剖析仪表重生成的，所以不是 cslc 版本差异，L12 的判断成立。论文 §6.3 加了一维扫描的一段，§2 的"mem4d 约占 4 个 DSR"注明是推的、探针待测，§7 改为"全一维描述符"。

## 42. 集群跑不了时的模拟器方案（2026-12-01，`experiments/sim6/`）

集群 run 路径坏了（client 1.14 对 server 1.20.2）。决定：待测的 33 个包（batch5 C/D/E + batch6 P/A/B/M）在 SDK 模拟器上跑，基线也在同一个模拟器上跑，论文里模拟器数按 STYLE 规则 11 单独标；另跑一个**标定集**（25 个已有 CS-3 数的包，用服务器上产生过真机数的原目录，不重生成）得到 sim/CS-3 的比值。比值在内核间稳定就把模拟器数当真机代理，不稳定就只报模拟器内的相对比较——§7 加"模拟器可信度"一段，两种结果都写得出来。真机恢复后同一批包直接上真机。

**包的来历**：batch5/6 的生成命令当时没记。`sim6/regen.py` 按包名重建了每条命令（`wc.py gen dag|spmv|gemv|role`、`stencil_eq.py`、`gen_gemv_tree.build` + `gemv_trees_batch5.json`），`--check` 模式把 hw 方言重生成后与原包逐文件比对。结果：batch6 A 的 2-D 九包、M 两包、SpMM N=32 两包逐字节相同；A 的 `_1d` 三包和 B 两包只差循环尾部两条相互独立的 `@increment_dsd_offset` 的顺序与 JSON 的浮点写法（expected_store 数值差 0）；batch5 C 八包差的是后来的库裁剪（原包还带着没用的 `gemm_add`）。两处**真差异**：
1. **batch5 E 三个 GEMV 双树包协议发错**：标题是 taskproto，代码是 D 协议（完成任务内 `advance_fn()`），不是 batch2 量过的 task 协议（`@activate(step_id)`）。它们是直接调 `gen_gemv_tree.build` 生成的，绕过了 `wc.py` 里 `emit_df_unrolled.PROTOCOL = "task"` 那一行。D 协议在 GEMV 上慢 12%（batch2），三包若照跑会把双树结论带偏。sim6 与 batch5/hw 里的三包都换成 task 协议版。
2. **`tilegen.FLAT_2D` 从未生效**：`Operand.__init__` 的局部变量 `flat`（折叠偏移的仿射式）盖住了同名布尔参数，`self.flat = self.two_d and flat` 对任何 2-D 语句都真，`_flat_ok` 的门被绕过。A 组文本不受影响（它们本来就该全走扫描；修后重生成逐字节相同——说明 A 组里每条 2-D 语句本来也都满足 `_flat_ok`），但 `dsr_probe_{2,3,4}` 被扫描形式替掉，原包里有 mem4d 只是因为它们生成在 FLAT_2D 进代码之前。参数改名 `flat_form`，`stencil_eq.py` 加 `--no-flat2d`（探针用），探针重生成后 mem4d 对象 2/3/4 各就位。regress 30/30。

**两种方言**：`sim6/hw/`（appliance 方言，服务器 cslc 的写法；它的模拟器是同一个 cslc，先跑这个）与 `sim6/sim/`（SDK 1.4.0 方言，DSD 带 `.fabric_color`）。每包目录有 `GEN_CMD`。运行：`CALIB=1 bash run_all.sh`（标定集）、`DIALECT=hw bash run_all.sh`（待测）。基线的模拟器命令在 `sim6/BASELINES.md`（官方 `RUN_TARGET=sim`、WaferLLM `WLLM_MODE=sim`、CereSpMM `commands_wse2.sh` 改 wse3、社区 LU 本来就是模拟器、HLRS `--simulator`、官方 25-pt、Tungsten 自带模拟器）。

## 43. 图 7 之外的基线扩充（2026-12-01，`experiments/sim7/`）

图 7 按"每个函数一根柱，我方最好实现对最强基线"重排后只有九根。`baselines/` 里有代码但还没变成柱子的四项做成了 sim7（模拟器口径，两种方言，与 sim6 同跑法）：(1) **归约原语**，新生成器 `compiler/gen_allreduce.py`（allreduce 写成块 DAG：行树 → 列树 → 广播，`add` / `copy` 瓦片核，`searched` 用 `reduce_tree_search` 以该 DAG 的 `cost_dag` 为代价），16×16 B=256 是 CereBench 的配置，模型 chain 10,780 / binary 3,718 / bine 3,578 / searched 3,578（搜索没有越过 bine），8×8 chain 5,484 / searched 2,856；基线 CereBench chain / xy2phase（Tungsten）、ring（CSL，无计时，要补 tsc）、SpaDA 的 collectives（编译器生成）。(2) **3D 7 点列 stencil** `stencil_col_8x8_Z64_T2`（`stencil_col` 要求 T 为偶数，单步 = 窗/2），基线官方 `7pt-stencil-spmv`、GLOW、EPCC diffusion、SpaDA laplacian，后两个是编译器。(3) **Matrix Market 输入的 SpMV**：`mtx:` 读入已支持，d05 / plaw12 的 .mtx 包与 batch4 的搜索点包 expected_store 逐字节相同（真机 10,823 直接可用），新加 R-MAT 512（`sim7/matrices/rmat_512.mtx`，6,144 非零）均匀切 26,544 对搜索点 6,754（模型）；基线官方 `spmv-hypersparse`（任意 .mtx）与 HLRS。(4) **2D 9 点**：batch6 A 的 heat 包对 Belli 论文的 `box2d-1r`（手写、tsc、同瓦片）。CG / power method / BiCGSTAB 按 Xulu 的决定不做。命令在 `sim7/BASELINES.md`。
`tilegen` 加了 `copy` 核，`make_initial_store.run_numpy` 加了 `copy` 语义。

## 44. sim6 报告（服务器 2026-12-02）的落账

**工具链**：cer-usn-01 有两套 SDK。1.4.0（`/home/caesar/workspace/cs_sdk/`）要 `.fabric_color` / `simd_64`、拒 `simd_max`，对 SS≤16 松（4 个 mem4d 也编过）；cs_sdk-2.10（`/software/cerebras/cs_sdk-2.10/`）与 appliance 同方言同严格度。所以 sim6 的待测组用 `sim/` 方言在 1.4.0 上跑，标定集（原 hw 方言目录）必须用 2.10。§42 里"先跑 hw 方言"那句对 1.4.0 不成立，已改 sim6 README。
**头条**：`dsr_probe_4_mem4d` 在 1.4.0 模拟器上编过（3,782），在 appliance 1.20 上 SS≤16。SS≤16 是 cslc 版本相关的，1.4.0 模拟器不能用来验证 DSR 预算；L9 的常数只能靠 appliance 站住。
**数**（1.4.0 模拟器，8×8，T=10 总数）：heat 16,447 / 1D 形式 28,277（1.72×）、grayscott 61,101 / 93,621（1.53×）、swe 38,026 / 49,571（1.30×），误差 e-7；小网格全过。FLAT_2D 的一次 mem1d 扫描不只能编，还比逐行快。GEMV f16：twolevel2 380、kary3 473、double_bine 583（n=64）；bine 1,508、double_best 1,719（n=512）——两种规模都是单树赢双树，与模型（n=64 单树 238 < 双树 256；n=512 双树 1,875 < bine 1,909）在 n=512 上方向相反，待真机。
**撞模拟器缺陷**（真机无此问题）：gemm f16 ×2、gemm_b16 ×2 queue-rebind；spmm f16 ×6、role_lu_256、role25d ×2 kernel stall。等 cluster。
**标定首点**：chol_generic_cyclic_8x8_64 模拟器（2.10）66,608 对 CS-3 68,444，比值 0.97。全集跑完给分布。
**图 7**：三个 application 柱换成模拟器实测（每步 1,645 / 6,110 / 3,803 对 Tungsten 7,724 / 15,816 / 24,522，比值 4.70 / 2.59 / 6.45），点纹标"模拟器"。Tungsten 侧配置未确认，比值先不进文字结论。

**更正（2026-12-02 晚，服务器指出）**：§44 里图 7 的三个 application 比值（4.70 / 2.59 / 6.45）错了，错在两处：拿我方 8×8 PE × 8×8 格的每步数去比 Tungsten 小配置的总周期，网格、瓦片、T 全不对齐。合法对比是同配置总周期对总周期：heat 4×6 PE、2×2 格、30 步 26,610 对 7,724（我方慢 3.44×）；gray-scott 2×2 PE、4×4 格、10 步 25,525 对 15,816（慢 1.61×）；swe 8×8 PE、1×1 格、50 步 156,256 对 24,522（慢 6.37×）。这和 §14 的模型判断（小配置慢 3 倍左右：每时间步 6 个子步、swe 18 个，每子步一次段协议往返，Tungsten 一步一次 sendrecv + compute）一致。两个 caveat：Tungsten 的三个数只有 §14 的转述，`RESULTS_sim_2026-11-26.md` 不在仓库里，要在 Tungsten SDK 上同配置重跑才算坐实；我方三个数是 1.4.0 模拟器的，2.10 重跑中（标定比值 0.97–0.98，预计差 2–3%）。图 7、7.1、PLACEHOLDER_VALUES 已改。设计项：时间步内相位融合（一步一次 halo 交换），未建。

## 45. 相位融合（2026-12-02；`experiments/batch7/`）

目标：一个时间步一次 halo 交换，去掉 §44 里"每时间步 6 个子步、每子步一次段协议往返"。做了四处，都在通用层，不是 stencil 专用：
1. **透明算子**（`blockdag.BlockDAG.levels`）：`view`（帧的矩形别名，发射为空）和 `*_reflect`（边缘 PE 把自己的内边复制到 ghost）取其生产者的层而不是下一层。原来 view 单占一层、reflect 与 land 同写一帧被 WAW 规则再串一层，边缘 PE 和内部 PE 层数不齐，步数翻倍。`make_initial_store.run_numpy` 一步内先跑实算子再跑 view（view 是下一步发送才读的别名）。
2. **一轮一个 land**（`stencil_eq.exchange_views`）：E/W（或 N/S）两个方向收到的视图进同一个 land 算子；原来两个 land 写同一帧，WAW 串成两层、四个载体步。reflect 挪到本轮的 view 之前。heat 每两步 18 个调度步 → 9。
3. **子步合并等待**（`emit_interp.BATCH_WAIT`，`AsyncTracker.prewait`）：一个子步要发的全部传输，先把各自会等的东西（队列复用、缓冲冒险、微线程、4-D 视图上限）并成一次 WAIT，再全部 post。原来逐条 post 逐条等，一轮 4 次传输拆成最多 4 段。
4. **同源分色**（`fabric.DISTINCT_SOURCE_COLORS`，`Color.compatible` 按段流名里的步号判断）：同一 PE 在同一调度步发出的两条流不共色，否则共用一个输出队列只能串行。超出 6 个输出队列时 `gen_lean.build` 退回共色（`lowering.json` 的 `colours` 字段记下）。
结果（batch7 表）：heat 每时间步 4 段 → 3 段，模型 −10%（4×6）/ −4%（8×8）；gray-scott、swe 两场以上，8 个发送色超预算退回共色，段数不降，模型 −0～15%。执行器 12 包全对，regress 30/30，Cholesky / GEMV 包段数不变。
**后续**（同日）：下面 §46 把这两项都建了。

## 46. 场束与同步接收（2026-12-02；`experiments/batch7/` 重生成）

**场束**（`stencil_eq.BUNDLE_FIELDS`，`dataflow.view_name(..., nf, fs)` / `view_frames`）：一个相位一起交换的场在 store 里连续放（`emit_interp.program_df` 按 `S.bundles` 分配），一个方向的 halo 用一个 3-D 视图 `|f, r, c|{nf, nr, nc} -> store[f*fs + r*st + c]` 一次搬（`view_{nf}x{nr}x{nc}_s{fs}_{st}`，`mem4d_dsd`）。指令 `SEND2/RECV2` 的第 7 个参数编码 (nf, fs)。DAG 里 view 读束的全部成员、land 写全部成员，update 仍按场读写。gray-scott 一轮 8 次传输 → 4 次，发送色 8 → 4，队列和微线程回到预算内，同源分色不再退回。代价：束视图总是 mem4d（≈4 DSR），`MAX_VIEW4D_INFLIGHT = 2` 之下一轮的两个发送要先完成才能收，改成一次等全部在飞的 4-D 视图（原来逐个等，一个 post 一段）。`AsyncTracker.conflicts` 对同束的两个视图做矩形判断（原来按跨度判断，两个 ghost 列视图跨度重叠会误判冲突）。执行器（`interp_numpy` op 38/39 带帧数）、`make_initial_store.run_numpy`（view 堆叠成员矩形、land 拆回）、lint 都认。
**同步接收**（`emit_interp.SYNC_RECV`，指令 `RECVS` 41 / `RECV2S` 42）：在自己子步里发出的落地接收发成阻塞 `@fmovs(mem, fin)`，不要微线程、不要 `.activate` 完成任务、不进 `posted` 掩码（`AsyncTracker.post_sync` 先等队列上的旧异步操作和缓冲冒险，然后这条指令结束即完成）。发送保持异步；前瞻挂起（lookahead）不再提前 post 接收，只提前 post 发送。不死锁的论证：每个 PE 在子步 i 阻塞之前已经 post 了子步 i 的全部发送；子步按序推进；对子步序号归纳，所有子步 i 的发送都会发出，所以每个阻塞接收都会完成。段协议只剩队列复用前等本 PE 的发送完成，发送早已完成时内联推进。它改的是通用载体：Cholesky n=64 展开包的段数 7 → 6，GEMV 的接收是融合的 `@faddh`（recvadd），不受影响。`cost_dag` 还没有同步接收的代价项。
段数（class0，batch6 → batch7）：heat 11 → 6，gray-scott 15 → 7，swe 28 → 12（表在 `batch7/README.md`）。regress 30/30。
**生成代码复查**（gray-scott 8×8 `pe_class9.csl`、heat 8×8 `pe_class9.csl` 逐段读）：(1) 每段的顺序是"异步发两向 → 阻塞收两向 →（前瞻的下一轮发送）→ 更新"，发送总在阻塞之前，和不死锁论证一致；(2) 束视图声明 `|f, c|{2, 10} -> store[f*100 + c]` / `|f, r|{2, 8} -> store[f*100 + r*10]`，长度 20 / 16 与 `@set_dsd_length` 一致；(3) 复查时发现 `post_sync` 把阻塞接收也算进"在飞 4-D 视图 ≤ 2"，于是每轮收之前都先等自己的两个发送，一轮两段；改成阻塞的那个可以是第三个（探针 3 个 mem4d 过、4 个不过），一轮一段；(4) 剩下的段界：heat 是输出队列复用前等上一轮发送，gray-scott 是下一轮两个 4-D 发送加在飞的两个会到 4 个，先等前两个。两条还没在硬件上验过的假设：同步 `@fmovs(mem, fabin)`（MeshGEMV 的 `@faddh` 是同形式）；两个异步 mem4d 发送加一个阻塞 mem4d 接收同时在飞。待办：1.4.0 模拟器上 batch7 对 batch6 的 A/B；真机验证阻塞接收；`cost_dag` 加同步接收项。

## 47. 载体形式进入选择（2026-12-02；`experiments/sim8/`）

§46 之后对"差距在代码生成"的三条回应，原则是把写死的降级选择变成有代价、可选择的：
1. **瓦片核形式**（`tilegen.KERNEL_FORM` = vector | scalar | auto，`stencil_eq.py --kernel-form`）。scalar 形式：不向量化，同界的相邻循环嵌套融合成一个（`_fuse_loops`，只对逐元素语句），同一元素的连续更新链在寄存器里累加、存一次（`AccChain`，发成 `var acc: f32 = …; acc = acc + …; store[...] = acc`）。heat 2×2 格的更新核从 9 条 `@fmacs` 变成一个双重循环体。`cost()` 给 scalar 形式按项计价（`O_TERM`，初值 4，未标定），auto 取两者之小；默认仍是 vector，等 sim8 K 组标定后改 auto。模型现在的判断：只有 1×1 格 scalar 略胜，但 batch4 G3 说 DSD 形式硅上比模型慢 2.3–2.6×，所以小瓦片走哪边由 K 组定。执行器三个应用全对。
2. **融合接收的同步形式**（`emit_interp.SYNC_FUSED`，指令 `RECVADDS` 43 / `ADDFWDS` 44）：归约层的 `Y += stream` 和 `out = in + Y` 发成阻塞 `@faddh(y, y, fin)` / `@faddh(fout, fin, y)`，持有者一层是直线代码，没有任务。GEMV bine n=64 的持有者现在是 `matvec; @faddh(mem, mem, fin2); @faddh(fout2, fin3, mem)` 三行，和 MeshGEMV `comm_pe.csl` 的形式一致。不死锁同 §46（叶子先发；内部节点的发送在它的接收之后，树无环）。
3. **输出队列轮换**（想过，没做）：一个方向两个队列交替能去掉"复用前等上一轮发送"的段界，但 4 向 × 2 相 = 8 个发送色超过 6 个输出队列；而这种等待在发送早已完成时是内联推进，便宜，所以不做。
4. 专用 MeshGEMM 发射器与通用路径的逐条对照：未做。
sim8 三组 A/B（K 12 包、G 5 包、C 1 包）见 `sim8/README.md`。regress 30/30。


## 48. 外积形式的 GEMM 类瓦片、直接调用、两处修正（2026-12-02；`experiments/batch8/`）

动机：§36 tile1 包说瓦片核比公式慢 2.3–2.6×；`experiments/fit_tile.py` 找到原因：一维语句的价钱应按 pe_bench v1_rowfmacs（34.3 + n/0.498），b=8 的 GEMM 瓦片 64 条短指令里约三分之二是每条指令的固定开销（`tilegen.TILE_COST = "measured"`，tile1 三点 1.018 / 0.997 / 0.997；稠密 9 点 rms 对数误差 0.119，不带乘数；修了 `model_breakdown.KER` 漏 LU `gemm_sub` 的 bug）。n=64 Cholesky 的时间约等于每个面板 chol → trsm → syrk 串行链的瓦片延迟之和。
改动：GEMM 类瓦片改为外积形式（`tilegen.GEMM_FORM`，默认 "outer"）：每个 k 一条二维 `@fmuls`（A 列沿 c 广播、B 行沿 r 广播，零步长 mem4d）到 scratch `tile_tmp`，再一条扁平 `@fadds/@fsubs`；b=8 瓦片模型 3,799 → 1,179。chol / trsm 不改：三角区域每步大小在变，二维 DSD 长度须为常数，整块计算加辅助一维操作后模型无收益（chol 约 3,140 对 3,155，trsm 约 2,300 对 2,171）。DSR：逐操作数扁平 + 广播基 DSD 原地前进 / 复位，2 个 mem4d 对象，lint L9 通过。unrolled 载体直接调用瓦片函数。
修正：(1) 循环体内首次声明的池化槽位不再被当作已持有；(2) `tilegen.cost()` 用 `strides_of(K)`（chol 瓦片在调度里的价从 3,155 改为 2,758，与 tile1 拟合一致）。
模型（行 → 外积）：GEMM n=64 2.78×，Cholesky n=64 / 128 / 256 1.37× / 1.56× / 1.85×，LU n=128 1.71×；对官方：Cholesky n=128 0.86 → 约 1.35，n=256 1.21 → 约 2.23，n=64 0.48 → 约 0.65（仍输，关键路径上的 chol / trsm 瓦片与面板粒度，需改调度，2 月）。
验证与待办见 `batch8/README.md`：2.10 模拟器 A/B 六对；`role_chol_8x8_256` 需在服务器生成。


## 49. batch8 第一轮 CS-3 结果（服务器 2026-12-03，`results_cs3_20261203T055850Z`）与 `tile_tmp` 修复

集群恢复（SDK client 2.10.0，真机，`disable_version_check`）。12 包：6 个 row 全过；outer 只有 role LU 过，其余 5 个 cslc 报 `use of undeclared identifier`（`tile_tmp`）。
**唯一配对（同轮）**：role LU n=128 outer 196,978 对 row 240,628，**1.222×**（−18.1%），误差均 2.4e-7。模型（包内）outer 123,707 / row 218,036，预测 1.763×，高于实测。
row 各包（CS-3，单次）：tile1 gemm n=8 2,954；tile1 chol n=16 b=8 12,297；gemm 8×8 n=64 25,274（batch3 25,173）；chol 8×8 n=64 taskproto 66,369（batch2 68,444）；n=128 196,386（batch2 200,746）。
**模型偏差线索**：tile1 gemm row 实测 2,954（含单 PE 固定窗口）低于模型的瓦片本身 3,799：v1_rowfmacs 常数（从 chol/lu 的变长行拟合）高估了定长行、DSD 外提的 GEMM 行形式，所以 outer 的预测加速偏高。待 outer 的 tile1 数回来后按 GEMM 单独标定。
**失败原因**：`localgen.prune_library` 只保留被保留函数直接引用的声明；`tile_tmp` 只被它上面的 DSD 声明引用，于是被裁掉。role 载体不裁剪，所以 LU 通过；本地执行器与 lint 都不查声明，所以没发现。修复：裁剪对声明→声明取闭包；lint 新增 L13（tensor_access 读的数组必须已声明，旧包上报出、正常包无误报）。另：`tilegen` 循环尾的 DSD 前进按名字排序（原来遍历 set，顺序随字符串哈希种子变，包文本不可复现；语义不变）。
重新生成的 12 包：outer 5 个有 `var tile_tmp`；row 包与第一轮相比只差循环尾独立 `@increment_dsd_offset` 的顺序与 JSON 写法（expected_store 解析后相同），**第一轮 row 数仍有效**。换哈希种子重新生成逐字节相同；lint 12/12；csl_tile_exec 全过。


## 50. batch9：Cholesky 用 b=4 的块（2026-12-03；`experiments/batch9/`）

所有测过的 Cholesky 包都固定 b=8（batch2 regen 手工指定），统一粒度搜索从未在 Cholesky 上跑过。cost_dag（SILICON 常数，measured 瓦片）对 8×8 网格：n=64 外积 b=4 / 8 / 16 = 39,274 / 49,528 / 97,912，行形式 56,220 / 67,870 / 132,228；n=128 外积 124,259 / 136,524 / 215,653，行形式 211,908 / 212,512 / 295,725。b=4 缩短面板链，代价是尾部更新的指令开销；n=64 外积 b=4 对官方 32,595 约 0.83（仍输，b 已近拐点）。n=128 b=4 unrolled 每 PE 69.5 KB 不可行，用 role 载体，并加 role b=8 同轮基线。混合粒度（面板细、尾部粗）与面板内按列流水不在现有搜索空间（前端要求统一块大小），2 月设计项。

## §51 batch10：主表全部 kernel 用完整工作流重新生成（2026-12-03）
审计主表每个结果的来源后，凡是手工固定参数（b=8、bine 树、v1 协议、手选 SpMV 选项）或在瓦片修复前生成的包，都改由搜索入口重新生成：
`experiments/batch10/regen.py`（每个包的 GEN_CMD.txt 记录命令）。18 个包已通过 lint 与执行器检查；trsm_8x8_128、gemm_8x8_128、chol_8x8_256 生成超过 3 分钟，需在服务器上生成。
工作流改动：layering.RANK = "silicon"（SILICON 常数排名）；wc.py auto 加 --dtype / --no-check，role GEMM 自动加两轴 stagger；gen gemv --tree searched 修复 json 局部导入。
搜索选择：chol n=64 b=4 mirror_band；chol n=128 b=8 mirror_band（b=4 放不下）；LU n=128 b=8 cyclic，展开程序放得下；GEMM n=64 b=8 cyclic c=2（2.5D，需与 2D 在 CS-3 上对照）。
MeshGEMM 专用发射器不能由通用入口重现，未重新生成。

## §52 成本模型按 batch8/batch9 重拟合 + batch11 多配置包（2026-12-03）
`experiments/fit_outer.py`：二维语句 77.1 + n/1.371（原 13.6 + n/1.141），一维 RATE 0.548，SILICON TASK=60；十个 CS-3 稠密点 rms 0.257 → 0.122，outer/row 的高估消失，b=8 对 b=4 的实测排序在 cyclic 下恢复（搜索仍在 mirror_band 下选 b=4，所以 batch11 带 chol_8x8_64_b8 作 A/B）。
`experiments/batch11/`：31 个包（README 有基线配置表）。顺带修复：`wc.py search gemv` 现在把结果写进 gemv_tree_search.json；`gen spmv --design` 支持 --dtype；spmv_extract 把 xp 夹到列块宽度（R-MAT 的窄列块）；sparse.read_mtx 不再依赖 scipy。
Tungsten 差距的模型分解（每两步，最后一个 PE）：heat 我们 2,862 对 Tungsten 515，其中瓦片计算 1,440、任务与接收协议 1,320；Gray-Scott 8,981 对 3,163，瓦片计算 7,521（含 8 个 reflect 边界核）；SWE 7,624 对 981，计算 3,424、协议 2,520、等待 1,680。
§52 补充（同日）：`emit_interp.SYNC_TAIL_SEND`（指令 SENDS 45）——PE 最后一次接收之后、循环之外的发送改为阻塞的 `MOV(fout, mem)`，不再要完成任务；GEMV 包因此全程同步（matvec → 阻塞收加 → 阻塞加转发 / 阻塞发送），与 MeshGEMV 同形式。论文的 392 是异步载体时代的数；batch11 带同树换载体的 A/B（gemv_8x8_64_f16_bine）和 WaferLLM 树（twolevel2、double_twolevel2）。不死锁：阻塞发送之后该 PE 没有任何依赖其他 PE 的操作。

## §53 统一成本模型 + 前 K 名实测（2026-12-03）
三类 kernel 原来用三套常数排名（稠密 SILICON、稀疏 calib2、GEMV 树搜索自拟合），"预测最快"互不可比。`experiments/fit_unified.py` 用一组载体常数（HOP=1、LINK_W=1、TASK=45、HOP_PT=5）+ 各类瓦片开销函数，在 25 个 CS-3 点上联合拟合：rms 0.106（稠密 0.117、稀疏 0.100、GEMV 0.093）。`cost_dag.predict` 是唯一的排名函数，layering / wc.py auto、sparse.spmv_search、spmv_extract、gemv_tree_search 都改用它。LINK_W 固定为链路速率 1；自由拟合到网格边缘 0.25 只好 0.002。
前 K 名：`wc.py auto --top K`、`spmv_extract --topk K`（键 top:1..K）、`wc.py search gemv` 保存 RS.TOP（`gen gemv --tree top:k`）；去重只去掉完全相同的设计。batch13：17 个配置 × 4 候选，`pick_best.py` 统计模型第一名命中率。
