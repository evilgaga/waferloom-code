# batch17：补齐 8×8 的全部缺失实验（2026-12-04）

论文 Table 4 在 8×8（GEMM 另有 256²）上的所有空格都在这里。分三部分：**A 基线（CS-3）**、**B 我们缺的 kernel 包（服务器生成后 CS-3）**、**C 应用（模拟器）**。
所有 CS-3 测量统一口径：各 PE tsc 区间的最大值，3 次取中位数，同时保留三个原值。f16 包的数值检查用相对误差或逐步 f16 舍入参考，不用 1e-4 绝对门槛。
矩阵文件统一在 `batch17/matrices/`（plaw12_256 / plaw12_1024 是本批新写出的，与我们包里的矩阵逐元素相同；其余是已有文件的副本）。
结果目录：`experiments/batch17/results_<cs3|sim>_<UTC 时间戳>/`，每个基线一行，记录命令、配置、三个周期、误差、计时窗口说明。

## A. 基线（CS-3）

| # | 基线 | 配置（全部 8×8，除注明） | 命令 | 计时注意 |
|---|---|---|---|---|
| A1 | Sandoval LU（`baselines/community/Matrix-algorithms-in-cerebras/lu_factorization/many_elements_per_pe`） | n=64、128、256 | `./command.sh <n> 8`，按 batch2 的方法改 `--arch wse3` 与 appliance | 它打印的周期含边界进出数据；请同时报"只算分解"的窗口（如能分开）。n=128 替换草稿 612,480；n=256 若内存不够请报错误信息 |
| A2 | WaferLLM MeshGEMV（`baselines/run_waferllm.sh gemv`） | 8×8 n=64、256；**16×16 n=256**（脚本里加一行 `"16 256 256 1"`） | `bash run_waferllm.sh gemv` 和 `WLLM_SINGLE=1 bash run_waferllm.sh gemv` 都跑 | 238.6 是 WaferLLM 自己的稳态每次迭代；我们的数是单次计算窗。两个窗口都要，分列记录 |
| A3 | HLRS cerebras-spmv（`baselines/community/cerebras-spmv`） | rmat_512、west0497、dwt_512（8×8）；plaw12_256 在 **4×4**；plaw12_1024 在 **16×16** | `uv run python run.py run --mtx-file batch17/matrices/<m>.mtx --num-pes <P> --grid-height <h> --sync-timing --encoding resident`（8×8：64/8；4×4：16/4；16×16：256/16） | 与 batch4 的 plaw12 9,321、d05 11,879 同一命令、同一窗口。dwt_512 是 pattern 矩阵，值取 1（文件里已是 1） |
| A4 | CereSpMM csr_fp16（`baselines/community/CereSpMM/csr_fp16`） | d05_512、plaw12_512 × N=8、32 | `./format batch17/matrices/<m>.mtx 8 8 1 && python add_padding.py 1`；`python appliance_compile.py --params h:8,w:8,Mt:8,Kt:8,Nt:<N>`；`python launcher_run.py`（batch4 的三处移植补丁） | 记 bcast / compute / reduce 与总周期，compute 取关键路径 PE。我们的 SpMM 还卡在 D2H（batch16），基线可以先跑 |
| A5 | EPCC wse-stencil（`baselines/community/wse-stencil`） | **smoke-test**（正好是 6 邻居 Jacobi，与我们的 3D Jacobi 同一 stencil），Z=32、64、128，T=10 | `xdim=8 ydim=8 zdim=<Z> iter_count=10 ./driver.sh smoke-test -f --runs=3` | 请确认 xdim/ydim 是否含 halo PE：要的是 **8×8 个计算 PE**，必要时改成 xdim=ydim=8+2·halo。Z=64 替换草稿 14,210（来源不明的 25 点版本） |
| A6 | ~~Shah et al. SDDMM~~ | **已取消（12-04）**：SDDMM 不再作为对比项——基线是主机流式实现，计时逻辑与我们不一致，我们也没有搜索流式模式。请停止 SDDMM 的模拟器门控和硬件作业。 | — | — |

## B. 我们缺的 kernel 包（服务器生成，本地单次命令超过 3 分钟）

```
python3 experiments/batch17/regen.py chol_8x8_256 lu_8x8_256 spmv_16x16_1024_plaw12
```
与 batch13 完全相同（cost_dag.predict 的 top-4），输出到 `batch17/ours/<name>/r1..r4` 或 `top1..4`，每个目录有 `topk.json`。CS-3 上每个候选 3 次；role 包设 10 分钟超时。
（GEMV 三个配置的周期已在 batch12/13 里，缺的只是逐步 f16 舍入的数值校验，请用你的模拟脚本对 batch12/13 的 GEMV 输出跑一遍。）

## C. 应用（模拟器）

### C1. 我们的 heat（SDK 2.10 模拟器，与 batch14 相同流程）
`apps/` 下 8 个包（`packages_apps_sim.txt`）：4×6 t2 T30 / T60、8×8 t4 T30、8×8 t8 T30，每个配置 hw 方言与 `_sim` 方言各一个（按 batch14 的做法选用 2.10 模拟器能编译的那个）。Gray-Scott 与 SWE 的 6 个配置 batch14 已在 2.10 模拟器上测过，不重跑。

### C2. Tungsten（Labs SDK simfabric，`baselines/tungsten_labs/tutorial/projects/`）
在各应用的 `test.rc` 末尾加下面的行，`make TEST=<row>`。九个配置与 Table 4 一一对应：

| 我们的配置 | 应用 | test.rc 行 |
|---|---|---|
| heat 4×6，t=2，T=30 | heateq9pt | `t1 NX=4 NY=6 N=2 P=1 ARCH=sdr`（已有，7,724） |
| heat 4×6，t=2，T=60 | heateq9pt | 同 t1，但 `make-inputbin.py` 的 `niter=20`（30→60 步，求稳态每步） |
| heat 8×8，t=4，T=30 | heateq9pt | `wl8t4 NX=8 NY=8 N=4 P=1 ARCH=sdr` |
| heat 8×8，t=8，T=30 | heateq9pt | `wl8t8 NX=8 NY=8 N=8 P=1 ARCH=sdr` |
| Gray-Scott 2×2，t=4，T=10 | gray-scott | `t1 NX=4 NY=4 PX=2 PY=2 SQ=2 NITER=10 ARCH=sdr`（已有，15,816） |
| Gray-Scott 4×4，t=4，T=10 | gray-scott | `wl4t4 NX=4 NY=4 PX=4 PY=4 SQ=2 NITER=10 ARCH=sdr` |
| Gray-Scott 4×4，t=8，T=10 | gray-scott | `wl4t8 NX=8 NY=8 PX=4 PY=4 SQ=2 NITER=10 ARCH=sdr` |
| SWE 8×8，t=1，T=50 | swe | `n8 NX=8 NY=8 NSTEP=50 ARCH=sdr`（已有，24,522） |
| SWE 8×8，t=1，T=100 | swe | `wl8T100 NX=8 NY=8 NSTEP=100 ARCH=sdr`（求稳态每步） |
| SWE 2×2，t=4，T=50 | swe | `n8-nc4 NX=2 NY=2 NC=4 NSTEP=50 ARCH=sdr`（已有） |
| SWE 8×8，t=4，T=50 | swe | `wl8nc4 NX=8 NY=8 NC=4 NSTEP=50 ARCH=sdr` |

**计时（重要）**：11-26 的 Tungsten 数用的是它自己的口径（timer.w 采样或模拟器日志的最后指令周期），和我们的"各 PE tsc 区间最大值"不同。每个配置请报两个数：
1. 模拟器日志里**所有计算 PE 从第一条到最后一条指令**的周期（最接近我们的口径，作主数）；
2. 应用自己打印的数（timer.w / 默认输出），用于和 11-26 的记录对照。
已有的三行（heat t1、Gray-Scott t1、SWE n8）也按这个口径重跑一次。

## 跑完之后
我更新 Table 4、结果文档和表格；app 行改成 "模拟器对模拟器、同一计时口径"，脚注写明双方的模拟器（我们：SDK 2.10；Tungsten：Labs simfabric）。
