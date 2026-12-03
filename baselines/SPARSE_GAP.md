# 稀疏矩阵：我们生成的代码 vs 已有实现的差距（2026-11-27）

对象：我们的 `sparse.py` SpMV/SpMM（`spmv_dag` + `localgen.csr_kernels`，包
`spmv_csr_8x8_512_d05_binary` 等）对比四个已有实现。结论基于读代码，不是跑出来的数字；
我们自己的数字全部是 calib2 模型值（见 README_experiments 第 13 节），**没有一个是硬件实测**。

## 1. 策略层面

| | 官方 spmv-hypersparse | HLRS cerebras-spmv (resident) | CereSpMM (csr_fp16) | Shah et al. (无代码) | **我们 (spmv_dag)** |
|---|---|---|---|---|---|
| 驻留 operand | A（2D 划分，局部 CSC-like：col_idx/col_loc/col_len + rows） | A（COO，按 PE 行块分配 KY 行，列全宽 KX） | A 瓦片（CSR fp16） | **H（稠密 operand）驻留**，稀疏 A 流过 router PE | A 瓦片（csr/coo/ell/dia，按搜索选） |
| 划分 | 2D 网格，每 PE 一块 A，x、y 也按 2D 分布 | **1D 行块**：每 PE 一个行条带，x 整行复制 (KX=n) | 2D 瓦片 (Mt×Kt) | 行条带 + router/worker/accumulator 角色 | 2D 瓦片 b×b，`h×w` PE |
| 格式 | 自定义列压缩（按列遍历，x 流动时顺序消费） | COO scatter | CSR fp16 (+ COO / block_dia 变体，决策树选) | SELLPACK 类（切片 ELL） | csr/coo/ell/dia，`choose_formats("auto")` 按 nnz/行方差选 |
| 负载均衡 | 外部 `util/analyze.cpp` 重排矩阵 | 行块均分行数，不均分 nnz | 无（瓦片固定） | 未知 | **无**（瓦片固定，nnz 不均时 worst_tile 决定） |
| 精度 | f32 | f32 | **f16 乘 + f32 累加**（`@fmulh`，每 nnz 一条 DSD 指令） | f16/f32 | f32 |
| 多次调用 | x 每次从 host 传；y 留在 wafer | **全驻留**，host 只发命令 | 每 step 广播 B | — | 单次 run，无迭代循环（除 `set_repeat`） |

## 2. 通信层面

| | 官方 hypersparse | HLRS resident | CereSpMM | Shah et al. | **我们** |
|---|---|---|---|---|---|
| x/B 分发 | **双向“列车”**：x 块沿列向北、向南同时流（`north_train`/`south_train`），每 PE 用 switch 控制 wavelet 做转发，边算边收，双缓冲 | 无（x 整行驻留每 PE，H2D 复制 117 MB/65K PE） | `collectives_2d` 沿列 **broadcast** B 瓦片，广播后再算 | A 经专用 router PE 流式 | 多播：x_j 放在 (0,j)，**一次 multicast 向下整列**（静态路由，不转发） |
| y 归约 | **东西“列车”**：稀疏 y（vals+rows）沿行流动，接收方 `fadds` 后转发，逐 PE 累加，到边界 PE 汇总 | **EW 链**：`@fadds(send_ew, mem_ew, recv_ew)` 边收边加边发，实测 13.7 cycle/PE + 1.13/word | `collectives_2d.reduce_fadds` 沿行归约到列 0 | N→S 归约到 accumulator | `tree=chain`（右到左逐 PE `fadds` 转发，等价 HLRS EW 链）或 `tree=binary`（stride 1,2,4 两两相加，log w 步） |
| 消息粒度 | 变长，带 rows 索引（稀疏 y） | 定长 KY 词 | 定长 Mt×Nt | — | **定长 b×N 稠密块**（P_ij 稠密，即使 A_ij 几乎全零也发整块，除非被 `prune` 删掉） |
| 计算/通信重叠 | **有**：列车每进一节就 `compute_north/south`，双缓冲 | 局部算完再链式归约（顺序） | 广播→算→归约三段**串行**，各自计时 | 流水线 | 段/步静态调度：同一 PE 内按步串行；不同 PE 的步天然重叠，但**没有**在一个 PE 内把收 x 与算 A·x 流水 |
| 颜色/任务 | 6 色 + 14 local task，switch 控制 wavelet，DSR 手工分配 | 1 色 EW + sync 模块 | collectives 占用若干色 | — | 每条静态路由一色（n=128 cyclic 17 色；mirror_band >22 → relay 回退） |

## 3. 瓦片内核（每 nnz 成本）

| 实现 | 内层循环 | 每 nnz 估计 |
|---|---|---|
| 官方 hypersparse `compute_north_fn` | 标量 `y[rows[k]] += x_val * vals[k]`，按列扫描（x_val 只取一次） | ~6–10 cycle（标量 while 循环） |
| HLRS resident `local_spmv` | 标量 COO scatter `y[r] += vals[k]*x[col[k]]` | README 预算 6–12；**16 PE 硬件实测 ~48 cycle/nnz**（文档说比预算慢 3–6×） |
| CereSpMM csr_fp16 | 每 nnz 每列 j 一条 `@fmulh` DSD（len 1）+ 标量 f32 累加 | DSD 开销主导，每 (nnz,j) ≈ 10+ cycle，但 fp16 省一半带宽 |
| **我们 `SPMV_csr`** | 标量 `acc += a[k]*x[col[k]]`（opcode 30），与 HLRS 同型 | 模型常量 7（**未校准**，HLRS 的实测 48 说明真实值可能高很多） |
| **我们 `SPMM_csr`** | 每 nnz 一条 `@fmacs` 向量指令（长度 N） | 模型 6+N（未校准） |

## 4. 差距小结（诚实版）

**我们已经覆盖、结构等价的：**
- 2D 瓦片 + 列广播 + 行归约，与 CereSpMM SA-BB 同构；`chain` 归约 = HLRS EW 链；`binary` 归约是三者都没有的点（log w 延迟，代价是颜色数）。
- 多格式（csr/coo/ell/dia）+ 按矩阵统计自动选格式，覆盖 CereSpMM 的 csr/coo/block_dia 决策树（我们的 dia 是 tile 级对角，不是 block_dia 的块对角，语义不同但覆盖同类矩阵）。
- 块稀疏剪枝 `prune` 能删空瓦片的整个 op 和消息，三个基线都是“瓦片固定、空也算”。

**我们明显落后的四点：**
1. **x 分发不是流式的。** 官方的双向列车让每个 PE 在 x 还没到齐时就开算、并把算过的 x 转发；我们是“整列一次多播、到齐再算”，一步内收与算串行。估计差距：每步少掉 ≈ 一个 b 词的多播延迟与计算的重叠，在 8×8、b=64 上约 100–200 cycle/步（模型里是 SEG + 多播词数，没有重叠项）。
2. **消息是稠密整块。** 官方和 HLRS 都发稀疏 y（值+行号）或恰好 KY 词；我们 P_ij 永远 b×N 个 f32。瓦片几乎全零时（hypersparse，nnz/行 < 1）我们多发 b 词、多加 b 次。`prune` 只在整块为零时救回。
3. **内核常量未校准。** SPMV 7 cycle/nnz 是猜的；HLRS 同型循环硬件实测 48。batch 2 跑完前，SpMV 的 calib2 数字只能看相对（格式之间、树之间），不能看绝对。
4. **没有 f16 路径、没有 nnz 均衡放置。** CereSpMM 用 `@fmulh` 半精度，官方靠外部重排；我们的搜索空间里没有这两个维度（已在待办：f16 sparse path、nnz-balanced placement）。

**它们落后于我们的：** 没有搜索（放置、树、格式都是手选）；CereSpMM 三段串行、每 (nnz,j) 一条 DSD；HLRS 的 x 全复制在 65K PE 以上不可行（117 MB H2D）；官方代码 1,988 行手工 DSR/队列/switch 分配，不可移植到别的划分。

**要缩小差距最值的两件事（按收益/代价）：** (a) 把 x 多播拆成按 b/2 词的两段并让瓦片内核按段开算（相当于官方列车的最小版本，改 `spmv_schedule` 步划分 + kernel 接受分段 x）；(b) 在 `tile_cycles` 里用 batch 2 的 SpMV 硬件数替换 7/8/6 常量，再决定要不要做稀疏 y 消息。

## 5. 进度（搜索维度补齐）

| 缺维 | 状态 | 位置 |
|---|---|---|
| `xp` x 流水线（官方列车） | 已加，2026-11-27 | README_experiments §17，RUN_ORDER 20 |
| `reorder` / `split`（官方 analyze.cpp、HLRS 行条带） | 已加，2026-11-27 | README_experiments §18，RUN_ORDER 21 |
| `x_src ∈ {top, mid}` 双向流 | 代数层已证可推导（两条列车 = 两棵子树相加），DAG 构造未做 | README_experiments §19 |
| `dtype` f16 乘 f32 累加（CereSpMM） | 未做 | |
| `stationary ∈ {A, X}`（Shah et al.） | 代数层已证可推导（I5 转置），DAG 构造未做 | README_experiments §19 |
| `msg ∈ {dense, sparse}` y 稀疏消息 | 未做（动调度器静态消息长度假设） | |
