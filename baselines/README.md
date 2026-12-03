# baselines/ — 能拿到的开源对照代码（2026-11-26 整理）

目的：把所有开源 baseline 放在一个目录里，用**和我们的包一样的计时口径**（每个 PE 的 end − start 时间戳，报 max/min）先把对照数定下来。来源与 commit 见 `SOURCES.txt`（都是 `git clone` 的原样拷贝，去掉了 `.git`、`compile_out`、`__pycache__`）。

## 目录

| 目录 | 内容 | 许可 | 适用 SDK |
|---|---|---|---|
| `official_v1.4.0/benchmarks/` | Cerebras `csl-examples` **v1.4.0** 全部 22 个 benchmark（原样） | Apache-2.0 | 模拟器 SDK 1.4.0（`param x: comptime_struct`、`.fabric_color` 写法） |
| `official_v2.10.0/benchmarks/` | Cerebras `csl-examples` **v2.10.0**（2026-04-26）全部 benchmark（原样） | Apache-2.0 | SDK 2.10 / 真机栈：wse3 下 fabout_dsd 不带 `.fabric_color`，`param memcpy_params;` 不带类型——正是 batch 1 时真机 cslc 要求的两条（lint L3/L7），所以**真机用这一版** |
| `official_timed/` | 由 `patch_timing.py` 从 v1.4.0 生成的**带计时**拷贝：`cholesky`、`gemm-collectives_2d`、`gemv-collectives_2d` | 同上 | 模拟器 |
| `official_timed_v2.10/` | 同一补丁打在 v2.10.0 上 | 同上 | 真机 |
| `waferllm_sdk2.10/` | WaferLLM（OSDI'25）`main`：MeshGEMM、MeshGEMV、SUMMA（2026-06-12 迁到 SDK 2.10 / WSE-3 only；带自己的 warmup/repeat 计时） | 见 LICENSE | SDK 2.10（真机用它；我们之前 col1 跑的就是这个路径：`run_device.sh P M K N`） |
| `waferllm_wse3dev/` | WaferLLM 分支 `che/wse3-dev`（2026-01-07，SDK 1.x 时代的 WSE-3 版，`MeshGEMM/WSE-3/run_wse3.sh`） | 同上 | 如果真机栈不吃 2.10 版就用这个 |
| `spada/` | SpaDA（spcl，2026-10-12）：stencil DSL→CSL 编译器 + `samples/`（laplacian、one_d_diff、advanced_stencils、GT4Py 实例） | 见 LICENSE | 编译器类 baseline，只对 stencil；之前的试验在 `experiments/spada_test*` |

## 第二轮搜到的（2026-11-26 晚，`baselines/community/`，去掉了 .git / 二进制 / pdf，commit 在 `SOURCES.txt`）

| 目录 | 来源 | 许可 | 内容 | 对我们的意义 |
|---|---|---|---|---|
| `community/Matrix-algorithms-in-cerebras` | UPV 硕士论文（A. Sandoval，2025-04），GitHub apdelsm | **无 LICENSE 文件**（引用论文、可跑可比，不能再分发） | **LU 无主元**（one / many elements per PE）、**Cannon GEMM**、QR Givens；`cslc --arch=wse2`，f32，`--params=M,grid_size`；只在模拟器跑过（cycles 含 H2D/D2H） | **LU 第一次有第三方实现** → LU 可以回到论文里；要先把 arch 改成 wse3（队列初始化 + 去 `.fabric_color`，和我们 hw dialect 一样）、加 tsc、把窗口改成"数据驻留后"再比 |
| `community/thesis_25_belli` | HLC-Lab（博洛尼亚）2025 硕士论文 | 无 LICENSE 文件 | 2D stencil **star2d / box2d**（参数 radius、grid、iterations，默认 wse3，带 `<time>` 时间戳，appliance 脚本）+ CPU 参考 | **5 点（radius=1 star）/ 9 点（radius=1 box）stencil 的第三方 CSL 基线**，配置可对齐 8×8、64²、T=10 |
| `community/CereBench` | LLNL，2026-11（MIT） | MIT | 微基准：ping-pong、chain / ring / xy-two-phase allreduce、CG dot-product 链、延迟热图、`run_compare_gemv.py`、`hw_lifecycle_timing.py`；部分还有 Tungsten `.w` 版 | allreduce / 延迟 / 带宽的**第三方校准数据**（成本模型常数 HOP、LINK、SEG）；gemv 对比脚本 |
| `community/csl-pp-cgo27-artifact` | TU Darmstadt，CGO'27 "Structured Coroutines for the WSE"（Apache-2.0 + LLVM exc.） | Apache | csl++（CSL 加 async fn/task 的预处理编译器）+ 基准：CG、BiCGSTAB、`gemv-collectives_2d` 的协程版，SDK 2.10 | 载体协议（"直接调用下一段" vs 任务往返）的**相关工作**；其 gemv 协程版可作第三个 GEMV 对照 |
| `community/wse-stencil` | EPCC / xdslproject（arXiv 2601.17754 的代码，2026-01，BSD-3） | BSD-3 | xDSL 0.35 + `mlir-opt` + `cslc` 的流水线：输入是 MLIR stencil dialect（`*.mlir`），`driver.sh <profile>` 生成 CSL、编译、跑模拟器/真机（`--target=3`，`-f` 真机，`-s` 出 slurm）；基准 loop-kernel（3D 6 点 Jacobi）、diffusion / acoustic（13 点）、25-point（官方 25 点的 MLIR 版）、uvbke；规模 small 100×100 PE、medium 500×500、large 750×994，每 PE 一列 z（450–900）向量，f32；halo 用官方 `stencil_comms.csl`/`oned_exch.csl` 库，计时是每 PE tsc end − start（和我们同口径） | **stencil 的"编译器对编译器"基线**（比 SpaDA 成熟：真机跑过、有论文数）；但它是 3D 一列一 PE 的映射，我们是 2D 一块一 PE，已给我们的 stencil 加了同样的列映射（`wc.py gen stencil --mapping column --Z 64 --T 10` → `experiments/batch2/hw/stencil_col_8x8_Z64_T10`，README_experiments 第 11 节）；对照命令在它的仓库里：`xdim=8 ydim=8 zdim=66 iter_count=10 ./driver.sh loop-kernel-small --target=3 -f`（zdim 含 halo 2，内部 64）。**它生成的 CSL 就是 stencil 的主 baseline**（已发表、BSD-3、WSE-3 真机跑过，同口径同映射同方程）：五个基准都能用，先跑 loop-kernel；其中只有 25 点另有手写上限（官方包），那一个点报三列（手写 / 它生成 / 我们生成），其余报两列。跑之前要装 `xdsl==0.35` + `mlir-opt`；论文用 SDK 1.3.0，生成的 CSL 若是 `.fabric_color` / `comptime_struct` 老方言，真机上按 batch 1 的两条改法处理 |
| `community/GLOW` | GMG V/W-cycle 3D Poisson on WSE-3（Apache） | Apache | 改过的 `stencil_3d_7pts`、allreduce 库，SDK 1.4.0 | 范围外（3D 稀疏），只借其 7 点 stencil / allreduce 写法 |
| `community/rba` | beittech Reduce-Broadcast-Apply 框架（Apache，仅 2.10 模拟器） | Apache | reduce→broadcast→apply 的通用框架 + isosurface 例子 | "广播 + 规约"模式类的另一个框架型对照；未上真机 |

没拿到代码但要写进 related work 的：**Fabrica**（arXiv 2608.25124，LLM agent 把 CUDA 翻成 CSL 并优化，Fabrica-Bench 49 对任务含 Cholesky/GEMM/GEMV/Laplacian，和手写 CSL 比 geomean 3.47× on WSE-3；**未公开代码**）——这是我们 agent 层最近的对手；**WaferTetris**（arXiv 2611.18527，wafer 上的自由映射）；LLNL SC'24 MD artifact（只有 CPU/GPU 复现脚本，无 CSL）。

**修正前面一句话**：Tungsten 教程和 Aviary 应用**是能跑的**（`make TEST=<row>` 用 tarball 里的 `simfabric-sdk`；README 第 6 节说明用 Cerebras SDK 模拟、也能上真机），我们自己测出来的数可以写进论文，只是代码不能随包分发。所以 stencil 的对照可以有三家：belli 的 CSL、SpaDA 生成的、Tungsten `12-iterative-solver` / `heateq9pt`。

## 第三轮（2026-11-26 晚，`community/` 追加）

| 目录 | 来源 · 许可 | 内容 | 对我们的意义 |
|---|---|---|---|
| `community/yale-wse-gemm-experiments` | GitHub Wang-oss-tech/Wafer-Scale-Accelerator-Experiments（耶鲁学生 2026-05 的工作仓，**无 LICENSE、未发表**） | SUMMA 的一串手写变体：`gemm-collectives_2d`（f32/f16）、手动组播、流水线双色组播、f16 优化版（有 48 位 tsc）、**2.5D c=2 实验**（每 PE 预存 2 对 A/B 块，剩余步用 `@fmovh` 双树广播）、`summa_overlapping_experiment`、GEMV 流式实验、bandwidth-test、`performance_model.md`（按 task 拆的周期表）；目标 SDK R_2.6.0 / WSE-3 | 和我们 GEMM 的搜索空间几乎重叠（组播方式 × 流水线 × 2.5D × 精度），是手写能到哪里的一个参考；不能作论文 baseline（未发表无许可），可作设计参考和"手写上限"的内部对照 |
| `community/nbody-n2-wse3` | jmazzatorta，2026-11，无 LICENSE | O(N²) 引力 N 体，粒子块沿双向蛇形环在全片循环，leapfrog，appliance 脚本 | 环移（Cannon 式）通信模式的另一个实例；范围外 |
| `community/cerebras-spmv` | HLRS（ISC26 发表，Apache，Zenodo DOI） | WSE-3 SpMV，多种编码模式，测试齐全 | **SpMV 的第三方基线**（我们的 CSR 瓦片 SpMV/SpMM 见 README_experiments 第 13 节）；官方 `spmv-hypersparse` 是第二个 |
| `community/mc_on_accelerators` | Argonne（Tramm 等，arXiv 2311.01739，Zenodo DOI，2024） | Monte Carlo 截面查表核的 CSL 全实现 + `sdkwrapper`（编译/运行封装） | 范围外；`sdkwrapper` 的 appliance 封装可参考 |
| `community/cerebras-simtracer` | TU Darmstadt，MIT，2026-08 | 把模拟器 CTF trace 转成 speedscope 火焰图 / Perfetto（派发率、wavelet 率、fabric 背压、路由器状态计数器）、逐 PE 指令查看器 | **工具**：定位我们固定开销（段协议、排空、预取）的最直接手段，下次模拟器跑完接上 |
| `community/cerebras-kernel-challenge` | Cerebras 招聘题（Top-K kNN）参考包 | SPEC + numpy 参考 + 正确性测试，无 CSL 实现 | 无 |
| `community/CereSpMM` | AnonymousSC2026，GPL，SC'26 投稿 | SpMM（csr_fp16 / coo_fp16 / block_dia，SA-BB：B 沿列广播、C 沿行 reduce_fadds，collectives_2d） | **SpMM 的第三方基线**（与我们 `spmm_*` 同一算法结构，差距见 `SPARSE_GAP.md`） |

到这里 GitHub 上能搜到的 Cerebras SDK/CSL 公开代码基本穷尽（关键词 cerebras sdk / csl / cslc / SdkRuntime / wafer-scale / WSE-2 / WSE-3 / tungsten 各搜一遍）。对论文有用的新增只有一个：耶鲁的 SUMMA 变体作为 GEMM 手写上限的内部参考；其余是工具或范围外。

## Tungsten（Cerebras Labs SDK）的例子——不是开源，但你有

`sdr-toolset-cfc8374.tar.gz`（2026-11-24 下载，43 MB）里 `share/tutorial/` 是全部 Tungsten/Paint 教程和 Aviary 应用的**源码**（`.w`、`bench.paint`、Makefile、`ref.py`/`check.py`、`test.rc`），每个文件头 `Copyright (c) 2025/2026 Cerebras Systems Inc. All rights reserved.`，tarball 里没有 LICENSE 文件，labs.cerebras.ai 自称 research preview、要申请才给——所以**只能自己用、不能放进任何发出去的包**（`.gitignore` 已排除 `baselines/tungsten_labs/`）。我已把 `share/tutorial/`（19 MB）解到 PC 的 `baselines/tungsten_labs/tutorial/`，`share/tungsten/README.md`（工具链用法：`$LABS_SDK`、`make TEST=<row>`、`tungsten-tutorials -f projects/<app>`、模拟和真机）在 `tutorial/TUNGSTEN_README.md`。编译器本身是 `bin/carbide`（Tungsten→PE 代码）+ `bin/paint`（布局/路由/镜像）+ `bin/simfabric-sdk`，也在 tarball 里。

里面和我们目标有关的：

| 例子 | 内容 | 对我们的意义 |
|---|---|---|
| `ext-algorithms/matrix-multiply` | 输出驻留脉动阵列：M×N 个 PE 各算 C 的**一个元素**，A 行从左流入、B 列从上流入；测试 `tutorial` 2×2×2（8 PE）、`rect` 3×5×4（19 PE）、`square` 8×8×8（80 PE），整数 HP；README 给出周期公式 17 + 5K + 2·max(M,N)，并讨论四种布局（PE 数/色数/时间） | 粒度是一个元素一 PE，和我们块级 GEMM 不同规模；只能作"Tungsten 写法 vs CSL 写法"的定性对照，不是性能 baseline |
| `main-3-rows/09-broadcast-and-reduce` | 一行 PE 的 allreduce（reduce + broadcast），带 `cycles.py` 读时间戳 | 对应我们的归约树 GEMV 的"行归约"部分；表里有 (K, M) → cycles |
| `main-4-grids/11-grid-of-blocks`、`12-iterative-solver` | Jacobi 5 点 halo 交换；加全网求和的迭代求解器（B=4 时 update 134 周期、allreduce 73 周期） | 和我们 `stencil_2d` 同类，可做 stencil 的 Tungsten 对照 |
| `projects/heateq9pt` | 9 点热方程，NX×NY 个 PE 各 N×N 子域、ghost 宽 2P，带 `timer.w` | 9 点 stencil 的直接对照（`experiments/stencil` 里我们只有 5 点手写 11,173） |
| `ext-algorithms/grid-physics`（wave / gray-scott / periodic） | 带边界条件的 stencil，每步约 120 周期（wave） | 同上，规则 stencil 类 |
| `ext-collectives/*`（barrier-and-broadcast、fabric-adder、message-collectives、switch-protocols） | 集合通信的写法和 switch 协议 | 我们"消息打包 / switch 截边缘"（待办第 9 项）的参考写法 |
| `projects/hpcg`、`fft`、`snap`、`pic`、`swe`、`mdlj`、`eam`、`fem`、`gray-scott` | 稀疏 CG、FFT、输运、PIC、浅水、MD、FEM | 都不在我们"稠密块数据流"范围内；FFT/浅水可作未来扩展的目标 |

**没有**：Cholesky、LU、TRSM、块级 GEMM、GEMV——Tungsten 教程里的稠密线性代数只有那个元素级脉动 GEMM。Labs SDK 的时间戳读法（`cycles.py`、lesson 3）和我们的 tsc 口径不同（它读模拟器 log 的最后指令周期或 `timer.w`），比数时要换算到同一口径。

## 我们的每个目标对应什么 baseline

| 我们的目标 | 开源 baseline | 精度 | 规模对齐 | 之前已有的对照数（出处） |
|---|---|---|---|---|
| Cholesky 8×8 n=64/128/256 | `official_timed*/cholesky`：秩-1 右视，静态三角布局（只用 36/64 PE） | f32 | `P=8 NT=8/16/32` | CS-3，官方包 + 旧的 add_timing 补丁（服务器上）：n=64 **32,613**，n=128 **173,449**（`experiments/README_experiments.md` 第 13 行；batch 1 v2 我们 70,889 / 206,769） |
| GEMM 8×8 64³/128³（f32 通用路径） | `official_timed*/gemm-collectives_2d`：SUMMA（collectives_2d 库） | f32 | `P=8 T=8/16/32` | 还没跑过官方 GEMM；WaferLLM f16：8×8 64³ **6,043**、128³ **19,032**；256² 4096³ **607,121**（CS-3，WaferLLM 自带计时 max_cycle，5/50 稳态，README_experiments 第 11 行） |
| GEMM 256² 4096³（f16） | `waferllm_sdk2.10/MeshGEMM` | f16 | `run_device.sh 256 4096 4096 4096` | 同上 607,121 |
| GEMV 8×8 n=64…512 | `waferllm_sdk2.10/MeshGEMV`（双树归约，f16）；`official_timed*/gemv-collectives_2d`（f32，窗口含 scatter/gather） | f16 / f32 | `run_device.sh 8 64 64 1` …；`P=8 T=8/16/32/64` | WaferLLM CS-3 8×8：**238.6 / 318.4 / 635.4 / 1,752.3**（n=64/128/256/512，稳态 per-iteration）；256² n=4096 **1,424.1**；我们 batch 1 v2 bine 392（README_experiments 第 12 行） |
| 5 点 / 9 点 stencil | `official_v*/benchmarks/25-pt-stencil`（3D 25 点，结构不同）；SpaDA `samples/stencils.py` 生成的 laplacian | f32 | 需按 64² T=10 改参数 | SpaDA 之前在 `spada_test_v2` 卡在多相位 switch；手写 11,173 是我们自己的 `stencil` 手写版，不是开源的 |
| LU、TRSM、2.5D Cholesky、归约树 GEMV | **没有开源的 Cerebras 实现** | — | — | 只能和我们自己的 2D 版 / 官方 Cholesky 比；论文里要说明 |

## 计时窗口（比数之前先看这一段）

`patch_timing.py` 给三个官方程序加的是和我们 `emit_df_unrolled`/`emit_role` 完全一样的东西：`<time>` 模块，`tsc_start` 在内核入口，`tsc_end` 在该 PE 最后一次 `unblock_cmd_stream()` 前，差值 3×u32 导出成 `tsc`，`run.py` 打印 `max abs error vs numpy: …` 和 `cycles: max … min … | model: -`（和我们包的两行格式相同，`run_all.sh` 按这个解析）。

- **cholesky**：`f_chol` 入口 → `main()` 里 "fringe 已越过我" 的退出分支。输入在 `f_chol` 之前 memcpy 好，窗口和我们的包一致。最后结束的是右下角对角 PE。
- **gemm-collectives_2d**：`main()`（step 0）→ `f_exit`。A、B 预先驻留，窗口和我们一致。
- **gemv-collectives_2d**：`main()` → `f_exit`，**包含**片上把 x、b 从 PE(0,0) scatter 出去和把 y gather 到角落 PE；我们的 GEMV 包是 x 已在每个 PE 上。所以多导出一个 `tsc2`：从 compute task（x 广播完成后）起算，`run.py` 另打印 `cycles2`，这才是和我们可比的窗口。
- **WaferLLM**：自己的计时（`host_common.decode_timing`）：max_cycle = (所有 PE 的最晚 end − 最早 start) / repeat 次数，默认 warmup/repeat 5/50（GEMM）、10/100（GEMV），是稳态 per-iteration；`WLLM_SINGLE=1 bash run_waferllm.sh gemm` 把它改成 0/1，得到和我们一样的单次窗口。两种各记一列，不混。

## 怎么跑

```bash
# 模拟器（SDK 1.4.0 dialect）
RUN_TARGET=sim bash baselines/run_all.sh            # 10 个官方配置 -> results/baselines_sim.csv, logs/
# 真机（v2.10 dialect；build.sh 和我们的包一样是 cslc + cs_python run.py，run_batch_hw.sh 的 appliance 改法照搬）
RUN_TARGET=hw  bash baselines/run_all.sh chol       # 只跑名字含 chol 的
bash baselines/run_waferllm.sh gemm                 # WaferLLM MeshGEMM 四个配置（稳态）
WLLM_SINGLE=1 bash baselines/run_waferllm.sh gemv   # MeshGEMV 单次窗口
```

重新生成带计时的拷贝（改了补丁之后）：`python baselines/patch_timing.py` 和 `python baselines/patch_timing.py --src official_v2.10.0 --out official_timed_v2.10`。六个目录都过了 `compiler/csl_lint.py`（v2.10 版 OK；v1.4.0 版只报 L3 `comptime_struct`，那是 1.4.0 dialect 本身，模拟器需要它）。

## 先跑哪些

1. `official_chol_8_n64 / n128`（真机）：复现 32,613 / 173,449——确认新补丁和旧 add_timing 的窗口一致；再加 `n256`，这是 role_chol_8x8_256 唯一的对照。
2. `official_gemm_8_n64 / n128`（真机）：f32 GEMM 第一次有官方对照（之前只有 WaferLLM 的 f16）。
3. `official_gemv_8_n64…n512`：看 `cycles2` 和 WaferLLM 238.6/318.4/635.4/1,752.3 的关系（同是 8×8，一个 f32 collectives 一个 f16 双树）。
4. WaferLLM 两种窗口各一遍，把 238.6 这类稳态数和单次数分开记。


## 稀疏矩阵代码归档（2026-11-27 补充）

| 来源 | 代码 | 状态 |
|---|---|---|
| 官方 `spmv-hypersparse`（SDK 1.4 / 2.10） | `official_*/benchmarks/spmv-hypersparse` | 已归档，2D 划分，x 南北“列车”、y 东西“列车” |
| HLRS cerebras-spmv（ISC26） | `community/cerebras-spmv` | 已归档，resident/valtask/header 三种编码 |
| CereSpMM（SC'26 匿名） | `community/CereSpMM` | 已归档，SpMM，csr/coo/block_dia + 决策树选择器 |
| Shah, Becchi, Di, *Exploring Sparse Matrix Multiplication Kernels on the Cerebras CS-3*（arXiv 2604.27985） | 无代码 | 仅引用：SpMM/SDDMM，H 驻留、A 经 router PE 流式、N→S 归约，SELLPACK 类格式 |
| HyperWafer（ACM 10.1145/3770743.3804282） | 无代码（GitHub 搜索未找到） | 仅引用 |

与我们自动生成代码的策略/通信差距分析见 `baselines/SPARSE_GAP.md`。
