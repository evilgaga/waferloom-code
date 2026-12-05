# batch21：当前 lowering 下的 9 个应用配置 + 瓦片放大（SDK 2.10 模拟器）

## 目的
batch18 证实 new lowering（buffered blocking sends + merge_trivial）把 SWE 8×8 t1 的每步从 1,515 降到 601、heat 4×6 t2 从 720 降到 551。
拆分显示 heat t2 每步约 392 周期花在标量瓦片核上（4 个格点，每格约 98 周期），主要是循环控制和运行时下标计算。
本批：
1. 用**当前默认 lowering**重跑 Table 4 的 9 个应用配置（T 与 2T），得到可以直接进表的总周期和稳态每步周期；
2. 测新的编译器改动 `tilegen.UNROLL_SCALAR`（2026-12-05）：小瓦片的标量循环展开成常量偏移的直线代码；
3. 瓦片放大趋势：heat 8×8 PE 的 t16 / t32，Gray-Scott 4×4 PE 的 t16，并配 Tungsten 同配置。

## 变体
| 变体 | 含义 |
|---|---|
| `cur` | 当前默认：new lowering + `UNROLL_SCALAR`（标量循环 ≤160 次语句执行时展开） |
| `nounroll` | `cur` 加 `WL_UNROLL_SCALAR=0`，只在展开改变了代码的 4 个配置上生成（heat 4×6 t2、SWE 8×8 t1、Gray-Scott 2×2 t4、4×4 t4），用来单独量化展开的收益 |

所有包都是 `_sim` 方言（应用只做模拟器对模拟器）。`cur` 包都已通过 numpy 指令级执行器与 `wc.py check`；heat 4×6 t2 的执行器结果与期望**逐位一致**。

## 包（`sim/` 下 30 个 + 服务器生成 2 个）
**A. Table 4 的 9 个应用配置**，每个 T 与 2T：
heat 4×6 t2（T30/60）、heat 8×8 t4（T30/60）、heat 8×8 t8（T30/60）、Gray-Scott 2×2 t4（T10/20）、Gray-Scott 4×4 t4（T10/20）、Gray-Scott 4×4 t8（T10/20）、SWE 8×8 t1（T50/100）、SWE 2×2 t4（T50/100）、SWE 8×8 t4（T50/100）。
`cur` 18 个 + `nounroll` 8 个。

**C. 瓦片放大**（`cur`）：heat 8×8 t16（T30/60）、Gray-Scott 4×4 t16（T10/20）。
**heat 8×8 t32 请在服务器生成**（本地 numpy 执行器检查超过 3 分钟，没有放进仓库）：
```
python3 experiments/batch21/regen.py heateq9pt_8x8_t32_T30_cur heateq9pt_8x8_t32_T60_cur
```
注意：必须在包含 d69e2d2 之后提交的主工作树上生成（需要 `tilegen.UNROLL_SCALAR`、`SEND_BUF_WORDS`、`merge_trivial`），否则会退回旧 lowering。

## Tungsten（Labs simfabric），新增 6 行
与 batch17 C2 相同的流程与计时口径（所有计算 PE 首条到末条指令的最大值作主数）：

| 我们的配置 | 应用 | test.rc 行 |
|---|---|---|
| heat 8×8，t=16，T=30 / 60 | heateq9pt | `wl8t16 NX=8 NY=8 N=16 P=1 ARCH=sdr`（T=60 同 batch17 的做法） |
| heat 8×8，t=32，T=30 / 60 | heateq9pt | `wl8t32 NX=8 NY=8 N=32 P=1 ARCH=sdr` |
| Gray-Scott 4×4，t=16，T=10 / 20 | gray-scott | `wl4t16 NX=16 NY=16 PX=4 PY=4 SQ=2 NITER=10 ARCH=sdr`（T=20：`NITER=20`） |

已有 Tungsten 数里缺 T=2T 的配置（heat t4/t8、Gray-Scott 三个、SWE t4 两个）也请各补一次 2T，用来算 Tungsten 的稳态每步。

## 运行
SDK 2.10 本地模拟器，`PATH=.../cs_sdk-2.10 timeout 1800 bash build.sh`（无 `--cmaddr`）。模拟器确定性，每包 1 次即可。
请报：每个包的 cycles_max、cycles_min、最大绝对误差；以及每个配置的 (2T − T)/T 稳态每步。
结果目录：`experiments/batch21/results_sim_<UTC 时间戳>/`。

## Gray-Scott 0.76 的口径（回答 batch18 报告的疑问）
Table 4 的 0.76 是 Gray-Scott **4×4 PE、8×8 瓦片、T=10**：Tungsten 41,699 / 我们 54,774。Gray-Scott t16 的对照因此用 4×4 PE（本批 C）。

## 跑完之后
我更新 Table 4 的 9 个应用行（全部换成当前 lowering 的数）、7.2 的应用段，以及代价模型的每步开销项。
