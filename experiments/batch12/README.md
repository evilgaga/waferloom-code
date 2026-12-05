# batch12：batch10 / batch11 运行期间新增的实验（2026-12-03）

生成：`python3 experiments/batch12/regen.py`（每个包的 GEN_CMD.txt 记录命令）。CS-3 包 12 个（`packages_hw.txt`），模拟器包 3 个（`packages_sim.txt`），全部通过执行器与 lint。
和 batch11 的区别：代码生成打开了 `SYNC_TAIL_SEND`（PE 最后一次接收之后的发送改为阻塞，指令 SENDS 45）。

## 1. GEMV：全程同步载体
- 论文的 392 来自 batch2 的异步载体（`gemv_bine_8x8_64_f16_taskproto`）。12-02 起归约层是阻塞 `@faddh`（SYNC_FUSED），12-03 起叶子的发送也阻塞，GEMV 每个 PE 是直线代码：`@map(@fmach)` matvec → 阻塞收加 → 阻塞加转发 / 阻塞发送，与 MeshGEMV 同形式。
- 搜索出的树：`gemv_8x8_{64,128,256,512}_f16`（WaferLLM 实测 238.6 / 318.4 / 635.4 / 1,752.3）、`gemv_16x16_256_f16`。
- A/B（8×8，n=64）：`gemv_8x8_64_f16_bine`（与 392 同树，只换载体）、`_twolevel2`（WaferLLM 两级树）、`_double_twolevel2`（MeshGEMV 镜像两级树）。
- 对照：batch11 的 `gemv_8x8_256_f16`、`gemv_16x16_256_f16` 是同树、无阻塞尾部发送的版本。

## 2. 稠密 kernel 的接收方式
12-02 起落地接收默认阻塞（`SYNC_RECV`），只在 GEMV / stencil 上论证过。`chol_8x8_{64,128}_b8_syncrecv` 对 `chol_8x8_{64,128}_b8_asyncrecv`（cyclic，b=8，只差接收方式，`WL_SYNC_RECV=0`）。

## 3. app 的稳态每步（模拟器）
`heateq9pt_4x6_t2_T60_sim`、`grayscott_2x2_t4_T20_sim`、`swe_8x8_t1_T100_sim` 与 batch11 的 T30 / T10 / T50 包配对：稳态每步 = (cycles(2T) − cycles(T)) / T。
- 同一次模拟器运行里加跑 `experiments/sim6/` 的三个旧包（12-02 halo 改进之前），与 batch11 同名包对照。
- Tungsten 的数字来自 `timer.w` 的 tstamp 采样，不是 tsc end−start：请导出全部 tstamp，报告"首末采样差 / 其间步数"和原来的总数。

## 运行
优先级：GEMV n=64 的四个包 → 接收方式 A/B → 其余 GEMV → app。每个包重复 3 次，报告中位数。
结果目录：`experiments/batch12/results_cs3_<UTC 时间戳>/`（模拟器：`results_sim_<时间戳>/`）。
