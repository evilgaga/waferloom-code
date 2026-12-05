# 当前实验结果（2026-12-02）

口径：除特别注明外，均为 CS-3 片上 tsc 计时窗的周期数，8×8 PE，f32；GEMV 用计算窗。"比值" = 基线周期 ÷ 我方周期，大于 1 表示我方更快。
每个数后面标出来源批次，细节见 `experiments/README_experiments.md` 对应小节和各批次的 README。
本表只收测量值；论文草稿里尚未测量的数见 `paper/PLACEHOLDER_VALUES.md`，并列在文末"待测"一节。

## 稠密内核（CS-3）

| 内核 | 配置 | 我方 | 基线 | 比值 | 来源 |
|---|---|---|---|---|---|
| Cholesky | n=64，unrolled taskproto | 68,444 | 官方 32,595 | 0.48 | batch2 |
| Cholesky | n=128，unrolled taskproto | 200,746 | 官方 173,476 | 0.86 | batch2 |
| Cholesky | n=256，role 载体 | 813,996（我方修复版 821,621） | 官方 981,359 | 1.21 | batch2b |
| Cholesky | role n=64 / n=128 | 78,048 / 230,814 | — | — | batch2b |
| Cholesky | 2.5D c=4 对 2D，n=64 | 70,458 对 68,701 | — | — | batch2b A3 |
| Cholesky | 段载体 n=64 | 97,566 | — | — | batch4b G7 |
| LU | n=128，role | 241,546（batch2：243,015） | 社区 LU 未测 | — | batch2b |
| GEMM | n=64，unrolled | 25,173 | 官方 28,582 | 1.14 | batch3 B4 |
| GEMM | role 两轴错峰：2×2 n=32 / 8×8 n=64 / n=128 | 54,573 / 31,191 / 218,569 | 官方 n=128 144,952 | 0.66（n=128） | batch4 G2 |
| GEMM | 通用路径 f16，n=64 / n=128 | 17,271 / 134,586 | WaferLLM 6,044 / 19,032 | 0.35 / 0.14 | batch5 C |
| GEMM | MeshGEMM 专用发射器 f16，n=64 / n=128 / n=4096（256² PE） | 6,217 / 18,534 / 592,243 | WaferLLM 6,043 / 19,032 / 607,121 | 0.97 / 1.03 / 1.03 | col1 / col3 |
| GEMV | bine 树 f16，64×64，taskproto | 392 | 官方 1,639；WaferLLM 238.6 | 4.18 / 0.61 | batch2 |
| GEMV | batch1 载体上的四种树，n=64 f16 | 搜索树 531，3 叉 412，二叉 447，两级 476 | — | — | batch1 |
| TRSM | n=64，段载体 | 40,184 | 无 WSE 基线 | — | batch4b G7 |

单 PE 瓦片核（batch4 G3，tile1 包，三遍零噪声）：chol b=8 3,534；chol b=16 10,479（关掉 DSD 外提为 10,823）；lu b=16 9,356。
role_chol 每 PE 平均时间分桶（batch4 G3 prof 包）：n=64 时计算 / 协议 / 空等 = 7,542 / 5,647 / 30,080；n=128 时 = 40,718 / 13,216 / 139,741。
降低开关的 A/B（Cholesky n=128，batch2）：DSD 外提省 3.0%，穿透路由省 2.4%；直接段协议在 Cholesky 上持平，在 GEMV 上慢 12%，在 stencil 上慢 4.8%。

## 稀疏内核与 stencil（CS-3）

| 内核 | 配置 | 我方 | 基线 | 比值 | 来源 |
|---|---|---|---|---|---|
| SpMV | 512²，plaw12：均匀切 csr / nnz 切 / nnz 切 + snake 重排 | 11,555 / 9,087 / 7,238 | HLRS 9,321（第二遍 9,403） | 1.29 | batch2b E；batch3 B1 |
| SpMV | 512²，d05：csr 二叉 / 搜索点 | 12,383 / 10,823 | HLRS 11,879（两遍相同） | 1.10 | batch2b E；batch4 G4 |
| SpMV | 512²，band3：csr / dia | 18,170 / 2,051 | — | — | batch2b E |
| SpMV 提取器对枚举 | plaw6 / plaw24 | 5,903 对 6,688（−11.7%）/ 11,204 对 11,846（−5.4%） | — | — | batch4 G1，三遍相同 |
| SpMV 语句前端 | plaw12：coo / csr / SELL-4（LLM 插件） | 9,087 / 8,901 / 14,332 | — | — | batch2b |
| SpMM | d05：N=8 / N=8 xp2 / N=16 / N=32 | 21,618 / 26,782 / 28,252 / 41,816 | CereSpMM f16 N=8 约 104,416（跨精度，仅参考） | — | batch2b E；batch4 G4 |
| SpMM | plaw12：N=16 / N=32 | 23,251 / 34,317 | — | — | batch4 G4 |
| SDDMM | n=256，K=64，plaw12 | 166,126 | 无 WSE 基线 | — | batch4b |
| 块级 SpGEMM | n=256，plaw12 | 74,225 | 无 WSE 基线 | — | batch4b |
| 3D 列 stencil | Z=64，T=10 | 10,564 | EPCC / 官方 25 点未测 | — | batch2b H |

## batch8：外积形式对行形式（CS-3，2026-12-03 第一轮，单次运行）

| 包 | 行形式 | 外积形式 | 比值 |
|---|---:|---:|---:|
| role LU n=128 | 240,628 | 196,978 | 1.222（同轮配对；模型预测 1.763） |
| 单 PE GEMM b=8 | 2,954 | 待测（第一轮编译失败，已修复） | — |
| 单 PE Cholesky n=16 b=8 | 12,297 | 待测 | — |
| GEMM n=64 | 25,274 | 待测 | — |
| Cholesky n=64 taskproto | 66,369 | 待测 | — |
| Cholesky n=128 taskproto | 196,386 | 待测 | — |

来源：服务器报告 `results_cs3_20261203T055850Z`；细节见 `experiments/batch8/README.md` 与 README_experiments §49。

## SDK 模拟器（与 CS-3 数分开报告）

| 项 | 我方 | 基线 | 来源 |
|---|---|---|---|
| heat 9 点，4×6 PE，2×2 格，30 步 | 26,610 | Tungsten 7,724（它自己的模拟器） | sim6，SDK 1.4.0 |
| Gray-Scott，2×2 PE，4×4 格，10 步 | 25,525 | Tungsten 15,816 | sim6 |
| SWE，8×8 PE，1×1 格，50 步 | 156,256 | Tungsten 24,522 | sim6 |
| 8×8 格、10 步：一次 mem1d 扫描对逐行形式 | heat 16,447 对 28,277；GS 61,101 对 93,621；SWE 38,026 对 49,571 | — | sim6 |
| GEMV f16 n=64：twolevel2 / kary3 / double_bine | 380 / 473 / 583 | — | sim6 |
| GEMV f16 n=512：bine / double_best | 1,508 / 1,719 | WaferLLM（CS-3）1,752.3 | sim6 |
| 模拟器标定：chol n=64 unrolled | cs_sdk-2.10 66,608 对 CS-3 68,444（0.97） | — | sim6 calib，其余 24 包待跑 |

## 代价模型

- 稀疏常数：在 batch2b 的十个 SpMV/SpMM 包上重拟合，模型/实测在 0.95–1.07 之间（拟合误差，非留出验证）；两个 xp 包为 1.23 / 1.26。`experiments/fit_sparse.py`。
- 瓦片核：`tilegen.TILE_COST = "measured"`（2026-12-02），一维语句用 `pe_bench` 的 v1_rowfmacs 常数，tile1 三个内核为 1.018 / 0.997 / 0.997，留一验证 0.98–1.03。`experiments/fit_tile.py`、`fit_tile.json`。
- 稠密端到端：9 个 CS-3 点，新瓦片公式不带乘数时 rms 对数误差 0.119（`tilegen.cost` 改用内核自身步长之后）；旧公式统一乘 2.0 为 0.115（修复 `model_breakdown.KER` 漏掉 LU `gemm_sub` 的 bug 之后，修复前为 0.170）。
- 外积形式的 GEMM 类瓦片（2026-12-02，`tilegen.GEMM_FORM = "outer"`）：b=8 瓦片模型 3,799 → 1,179；端到端模型加速 GEMM n=64 2.78×，Cholesky n=64 / 128 / 256 1.37× / 1.56× / 1.85×，LU n=128 1.71×。CS-3 上第一个配对（role LU）实测 1.222×，模型预测 1.763×偏高；其余配对见 batch8 第二轮。

## 待测（论文草稿中暂为草稿值，不在上表）

SuiteSparse 三个矩阵上的提取器对枚举；社区 LU n=128；EPCC 与官方 25 点 stencil；SpMM f16 与 CereSpMM 同精度对比；GEMV twolevel2 / kary3 的 CS-3 数；batch5 / batch6 / batch7 / batch8、sim7 / sim8 全部包（集群 2026-12-01 起不可用）。运行顺序见 `experiments/SERVER_QUEUE.md`。
