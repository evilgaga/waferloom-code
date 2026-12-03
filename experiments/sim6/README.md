# sim6：真机排不上时，在 SDK 模拟器上把待测项跑完（2026-12-01）

集群的 run 路径坏了（client 1.14 对 server 1.20.2），cer-login-05 没了 python3.11。本目录把**所有还没真机数的包**（batch5 C/D/E + batch6 P/A/B/M，共 33 包）以模拟器口径重新生成，加一个**标定集**（25 个已有 CS-3 数的包，原目录原样跑模拟器），再加基线在模拟器上的构建命令（`BASELINES.md`）。
论文里模拟器的数按 STYLE 规则 11 标"模拟器"，与真机数分列；标定集给出模拟器/真机的比值，是模拟器数可信度的依据（§7 加一段）。有真机之后同样的包直接上真机，不用再生成。

```
cd experiments/sim6
CALIB=1 bash run_all.sh            # 1. 标定集：calib.csv 里 25 个原目录（产生过 CS-3 数的那份，不重生成）→ results_v1/results_sim_calib.csv
DIALECT=hw bash run_all.sh         # 2. 待测 33 包，appliance 方言（服务器 cslc 编过的那种）→ results_v1/results_sim_hwdialect.csv
DIALECT=sim bash run_all.sh        # 2'. 同 33 包，SDK 1.4.0 方言（DSD 带 .fabric_color）——只在 2 编不过时用
```
`build.sh` 不带 `--cmaddr` 的 `cs_python run.py --name out` 就是模拟器；模拟器是确定的（batch1 的 sim 两遍逐位相同），每包跑一遍即可。模拟器的 tsc 窗与真机一样是片上的。

## 0. 两个方言
`hw/` 与 `sim/` 的同名包只差方言开关（`emit_interp` / `emit_role` 的 `arch`）：`sim/` 的 DSD 带 `.fabric_color`、f16 用 `simd_64`，是 SDK 1.4.0 的写法；`hw/` 没有 `.fabric_color`、用 `simd_max`，是 appliance 的 cslc 1.20 接受的写法。服务器上有两套 SDK（2026-12-02 报告）：1.4.0 的模拟器只收 `sim/` 方言，cs_sdk-2.10 的模拟器只收 `hw/` 方言且对 SS≤16 与 appliance 同样严格。待测组在 1.4.0 上用 `DIALECT=sim`，标定集用 2.10。batch2b 时 stmt 包以 sim 方言在服务器上也编过（§30 bug #9），两种大概率都过。
每包目录里 `GEN_CMD` 是生成命令。`python experiments/sim6/regen.py --check` 把 hw 方言重生成到临时目录，与 batch5/batch6 同名包逐文件比对（.csl / .json 逐字节相同）——这是"sim6 的包就是 batch5/6 的包"的证据，结果见 §3。

## 1. 待测包（`packages_hw.txt` / `packages_sim.txt` 顺序）

| 组 | 包 | 回答的问题 | 对照的基线（模拟器上，`BASELINES.md`） |
|---|---|---|---|
| C 同精度 f16 ×10 | `gemm_generic_cyclic_8x8_{64,128}_tiles_f16`、`spmm_csr_8x8_512_{d05,plaw12}_N{8,16,32}_binary_f16`、`gemv_{twolevel2,kary3}_8x8_64_f16_taskproto` | GEMM 对 WaferLLM f16；SpMM 对 CereSpMM f16 同 N 同矩阵；GEMV 树与载体的差距分离。判错用相对误差 ≤ 1e-2（expected_store 是 f32） | WaferLLM MeshGEMM sim（§2）；CereSpMM Nt=8/16/32 sim（§3）；MeshGEMV sim（§2） |
| D 规模点 ×1 | `role_lu_8x8_256` | LU n=256 摊薄曲线 | 社区 LU n=256 sim（§4） |
| E GEMV 树 ×3 | `gemv_double_bine_8x8_64_f16_taskproto`、`gemv_bine_8x8_512_f16_taskproto`、`gemv_double_best_8x8_512_f16_taskproto`（树在 `batch5/hw/gemv_trees_batch5.json`） | R13 双树进搜索空间后，n=64 单树对双树、n=512 bine 对搜索最优双树 | MeshGEMV n=64 / 512 sim |
| P DSR 标定 ×3 | `dsr_probe_{2,3,4}_mem4d` | 一条 `@fmacs` 里 2/3/4 个 mem4d 哪个先 SS≤16——cslc 的 DSR 分配是编译期的，模拟器上同样会报，所以这组在模拟器上就能定 L9 的常数 | 无 |
| A 方程 stencil ×12 | `heateq9pt_*`、`grayscott_*`、`swe_*`（FLAT_2D rev3：瓦片语句是一次 mem1d 扫描，0 个 mem4d） | 三个 application 每步周期；2-D 对 1-D 每步差 | Tungsten 三方程 sim（§7） |
| B role 2.5D ×2 | `role_chol25d_c4_s02_8x8_{64,128}` | 2.5D 判决 | 对我方 2D role（标定集里的 `role_chol_8x8_{64,128}`） |
| M 内存抉择 ×2 | `gemm_generic_cyclic_8x8_128_b16_tiles{,_f16}` | 内存估计说 n=128 b=8 不合（44.1 KB）、b=16 合（24.7 KB）；b=16 对 b=8 的 134,586（真机） | WaferLLM n=128 |

## 2. 标定集（`calib.csv`，`CALIB=1`）
25 个包，每个有一个 CS-3 周期数（来源列写明批次）。跑它们在服务器上**原来的目录**（路径在 `calib.csv` 第 2 列，相对仓库根），不是重新生成的——重生成会把这几周的编译器改动混进去。覆盖的内核：Cholesky 展开 / role / seg 三种载体 n=64–256，LU role，GEMM 展开 f32/f16 与 role 错峰，GEMV bine，TRSM seg，SpMV csr/dia/搜索点/提取 vs 枚举，SpMM N=8/32，SDDMM，块级 SpGEMM，stencil_col，单 PE tile1。
产出一列比值 sim/CS-3；若比值在内核间稳定（例如都在 0.9–1.1），模拟器数可直接当真机数的代理；若不稳定，论文只报模拟器内的相对比较（我方对基线同在模拟器上），不把模拟器数换算成真机数。两种情况 §7 都写明。

## 3. `regen.py --check` 的结果
逐字节相同（.csl 与 .json 全部）：batch6 A 的 2-D 九包、M 两包、batch5 SpMM N=32 两包。
只差循环尾部两条相互独立的 `@increment_dsd_offset` 的顺序和 JSON 浮点写法（expected_store 数值差 0）：A 的 `_1d` 三包、B 两包、`role_lu_8x8_256`。
差后来的库裁剪（原包还带着没用的 `gemm_add` 等）：batch5 C 的 GEMM f16 两包、SpMM N=8/N=16 四包、GEMV twolevel2/kary3 两包——C 的 GEMM 两包真机数（17,271 / 134,586）是旧文本的，标定集里用的也是旧文本的原目录。
两处真差异，sim6 与 batch5/6 都已换成本目录的版本（README_experiments §42）：batch5 E 三个 GEMV 双树包原来发的是 D 协议而非 task 协议；batch6 P 三个 DSR 探针原来被 mem1d 扫描替掉（`tilegen.FLAT_2D` 开关从未生效的 bug，已修）。

## 4. 结果文件
`results_v1/results_sim_calib.csv`、`results_v1/results_sim_hwdialect.csv`（或 `_simdialect`）、基线按 `BASELINES.md` 末段。任何编译失败请回传 cslc 完整报错（文件、函数、行号）。
