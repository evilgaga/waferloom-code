# batch 4：待补实验（2026-11-30）

自包含：`hw/` 里 55 个包全部能直接 `bash build.sh`，`packages_hw.txt` 是运行顺序，`run_all.sh` 跑完写 `results_v1/results_hw.csv`。

```
cd experiments/batch4
REP=1 bash run_all.sh            # 第一遍 → results_v1/results_hw_rep1.csv
REP=2 bash run_all.sh            # 第二遍 → results_v1/results_hw_rep2.csv（G1 再跑 REP=3 bash run_all.sh spmv_）
bash run_all.sh role_gemm        # 只跑某一组：按包名子串过滤
```

口径与 batch2/3 相同：CS-3，8×8 PE，f32（标明的除外），片上 tsc 窗口；`run.log` 里 `cycles:` 行的 max / min 与 `max abs error`。两次运行之差就是噪声；展开载体的包两次应逐周期相同（batch3 B4 与稀疏包都是 0）。

## 各组回答的问题与判决

| 组 | 包 | 问题 | 判决 |
|---|---|---|---|
| G1 | `spmv_{extracted,enumerated}_8x8_512_{plaw6,plaw24}` ×3 遍 | 闭包提取是否找到枚举轴之外的更好点 | 提取器更快、差距 > max(基线噪声 0.9%, 官方 hw≈sim 偏差 1.7–5.9%)、方向与模型一致（模型 −10.4% / −7.7%）→ 成立；否则主张收窄为"覆盖 + 排序被硅片验证" |
| G2 | `role_gemm_{2x2_32,8x8_64,8x8_128}_stagger` | 两轴错峰是否绕开 +4 词落地撕裂 | 三个 err 都在 1e-5 量级 → GEMM role 数进主表（n=128 对官方 144,952、WaferLLM f16 19,032）；2×2 仍错 → 触发条件不止两轴并发 |
| G3 | `role_chol_8x8_{64,128}_prof`、`tile1_*` ×6 | 稠密模型 2× 偏差的两个因子分开（README §33：瓦片核 ×1.55、等待 ×2.4 是拟合，不是测量） | prof 的 run.log 打印 ops / protocol / idle 每 PE max/mean；tile1 给每种瓦片核的 实测/模型 比。两者直接变成 `tilegen.cost` 与 `cost_dag` 的常数 |
| G4 | `spmm_csr_8x8_512_{d05,plaw12}_N{16,32}_binary`、`spmv_auto_8x8_512_d05_binary_snake_nnz` | 同 N 对 CereSpMM；搜索在均匀矩阵上能否追回 HLRS 的 4% | N=32 的 store 4,727 / 4,601 词在 3,008（通过）与 5,120（失败）之间，链接失败就只报 N=16；CereSpMM 按 `BASELINES.md` 跑 Nt=8/16/32 同矩阵。d05 搜索点 < 11,879 → 追回 |
| G4b | `gemm_generic_cyclic_8x8_{64,128}_tiles_f16`、`spmm_csr_8x8_512_{d05,plaw12}_N{8,16}_binary_f16` | 与 WaferLLM / CereSpMM 同精度 | GEMM f16 n=64 对 WaferLLM 6,044、n=128 对 19,032；SpMM f16 对 CereSpMM 同 Nt。f16 的判错用相对误差 ≤ 1e-2（run.py 的绝对阈值是 f32 的） |
| G4c | `gemv_{twolevel2,kary3}_8x8_64_f16_taskproto` | GEMV 对 WaferLLM 238.6 的差距在树还是在载体 | twolevel2 就是 WaferLLM 的两级树（`reduce_tree.twolevel`）；它在我方载体上接近 238.6 → 差距在树的选择（模型排序）；仍在 392 附近 → 差距在载体协议，量化为 (我方 − 238.6) |
| G5 | stencil 方程 ×10 | 三个应用对 Tungsten 模拟器 | 每时间步稳态周期：(cycles 总) / T，对 Tungsten 7,724 / 15,816 / 24,522（它们是模拟器数，论文里标明） |
| G6 | `stmt_*` ×6 | SDDMM / SpGEMM 首个硅片数；方言修复后的 stmt 对照 | 四个 spmv/spmm 应与 batch2b 相同（9,087 / 8,901 / 14,332 / xp2 数）；sddmm、spgemm 报绝对值 |
| G7 | ring / seg ×9 | 颜色环对 segments 的代价；TRSM 首数；mirror_band 穿透版 | ring − seg = ADV + 整线 drain − 换绑；mirror_band ring < cyclic ring → 对称折叠成立；mirror_band 两包可能 .text/.bss 链接失败，留日志 |
| G8 | `role_chol25d_c4_s02_8x8_{64,128}` | 编译失败原因 | 只要 cslc 报错原文 |

## 这边还没生成的包（见 `TODO_generate.md`）

f16 瓦片核的 GEMM / SpMM / GEMV 包、WaferLLM 分治树入搜索空间、`role_chol_8x8_512`、`role_lu_8x8_256`、SuiteSparse 三矩阵的提取/枚举对。

## 服务器侧基线（见 `BASELINES.md`）

CereSpMM Nt=8/16/32；社区 LU（`Matrix-algorithms-in-cerebras`）n=128 8×8；官方 25-pt-stencil 与 EPCC wse-stencil 同 Z、同 T；WaferLLM GEMM n=128 已有 19,032。
