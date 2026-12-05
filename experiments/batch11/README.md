# batch11：最终结果表的多配置实验包（2026-12-03）

对应文档"WaferLoom 最终实验结果表"。每个工作负载 3 个左右配置，全部由搜索入口生成（同 batch10），成本模型已用 batch8/batch9 的 CS-3 数据重新拟合：
- `tilegen`：二维（mem4d，外积瓦片用的）语句 77.1 + 元素/1.371（原 13.6 + 元素/1.141）；一维 RATE 0.498 → 0.548。
- `cost_dag.SILICON`：TASK 30 → 60。
- 十个稠密点 rms log 误差 0.257 → 0.122（`experiments/fit_outer.py`，`fit_outer.json`）。
- 已知残差：GEMM 两种形式都高估约 20–25%；role Cholesky b=4 低估约 27%（role 载体在小块时的描述符/调度开销模型里没有）。

## 包（31 个已生成 + 4 个需服务器生成）
CS-3（`packages_hw.txt`，22 个）：
| 工作负载 | 包 | 搜索结果 |
|---|---|---|
| Cholesky | chol_8x8_64（b=4 mirror_band）、**chol_8x8_64_b8**（亚军 b=8 cyclic，A/B）、chol_8x8_128（b=8 mirror_band） | |
| LU | lu_8x8_64、lu_8x8_128（均 b=8 cyclic，unrolled + role） | |
| GEMV f16 | gemv_8x8_256_f16、gemv_16x16_256_f16 | 归约树搜索 |
| SpMV | spmv_8x8_512_rmat、spmv_4x4_256_plaw12、spmv_16x16_1024_plaw12 | extractor |
| SpMM f16 | spmm_8x8_512_{d05,plaw12}_N{8,32}_f16 | extractor（N 列） |
| SDDMM | sddmm_8x8_256_{plaw12,d05}_K64 | 语句前端 |
| 3D Jacobi | stencil_col_8x8_Z{32,64,128}_T10 | 列映射 |

SDK 模拟器（`packages_sim.txt`，9 个）：heat 4×6/t2（Tungsten t1）、8×8/t4、8×8/t8；Gray-Scott 2×2/t4（Tungsten t1）、4×4/t4、4×4/t8；SWE 8×8/t1（Tungsten n8）、2×2/t4（Tungsten n8-nc4）、8×8/t4。

服务器上先生成：
```
python3 experiments/batch11/regen.py chol_8x8_256 lu_8x8_256          # 每个 > 3 分钟
# SuiteSparse：下载 west0497.mtx、dwt_512.mtx 到 experiments/matrices/ 后
python3 experiments/batch11/regen.py spmv_8x8_west0497 spmv_8x8_dwt_512
```

## 基线需要跑的对应配置（同一机器、同一计时口径）
| 基线 | 配置 |
|---|---|
| csl-examples Cholesky | n=64、128、256（已有，batch2；可重测一次） |
| Sandoval LU | n=64、128、256（**全部需要测**，n=128 的 612,480 是草稿值） |
| WaferLLM MeshGEMV | 8×8 n=256、16×16 n=256 |
| HLRS cerebras-spmv | rmat_512、west0497、dwt_512（8×8）；plaw12 4×4/256²、16×16/1024² |
| CereSpMM csr_fp16 | d05、plaw12 × N=8、32（8×8，矩阵文件用 `experiments/batch3/matrices/`） |
| Shah et al. SDDMM | plaw12、d05，n=256，K=64（若其代码不支持该 K，告诉我改配置） |
| EPCC wse-stencil | Z=32、64、128，T=10，8×8（**全部需要测**，Z=64 的 14,210 是草稿值） |
| Tungsten（模拟器） | heat NX=4 NY=6 N=2 / NX=8 NY=8 N=4 / NX=8 NY=8 N=8；gray-scott t1 / 4×4 PE 4×4 / 4×4 PE 8×8；swe n8 / n8-nc4 / NX=8 NY=8 NC=4 NSTEP=50 |

## 运行注意
- **role 包设 10 分钟运行超时**：batch9 的 role b=8 outer 卡在 D2H 58 分钟（收尾未等待 posted 操作的风险，见 batch9 报告 §7）。
- 优先级：LU（含 Sandoval）→ GEMV → SpMV → SpMM / SDDMM → Cholesky A/B → 3D Jacobi（含 EPCC）→ app（模拟器）。
- 每个包重复 3 次，报告中位数与波动。

## 注意（2026-12-03）
本目录的包与服务器上正在运行的版本一致：本地是用 `WL_SYNC_TAIL_SEND=0` 重新生成的（12-03 下午新增的阻塞尾部发送不在这一批里）。之后新增的实验在 `experiments/batch12/`。
