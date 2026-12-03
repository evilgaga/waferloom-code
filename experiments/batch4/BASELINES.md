# batch 4 服务器侧基线（同机、同窗口；每个记两遍）

## 1. CereSpMM（`baselines/community/CereSpMM/`，GPL-3，三处移植补丁已在服务器）
同矩阵 `experiments/batch3/matrices/{d05_512,plaw12_512}.mtx`，8×8 PE，csr_fp16（它的 selector 若选 BCOO/BDIA 也跑，记它选的）：
```
cd baselines/community/CereSpMM/csr_fp16
./format <repo>/experiments/batch3/matrices/d05_512.mtx 8 8 1 && python add_padding.py 1
python appliance_compile.py   # --params h:8,w:8,Mt:8,Kt:8,Nt:{8,16,32}
python launcher_run.py        # 记 bcast / compute / reduce 与总周期；compute 取关键路径 PE
```
对照我方：N=8 21,618（batch2b）、N=16 / N=32 见 G4。精度 f16 对 f32，论文里标。

## 2. 社区 LU（`baselines/community/Matrix-algorithms-in-cerebras/lu_factorization/many_elements_per_pe/`）
```
cd baselines/community/Matrix-algorithms-in-cerebras/lu_factorization/many_elements_per_pe
./command.sh 128 8            # n=128, 8×8 网格；它的 run.py 走 cs_python，按 batch2 的方法改 --arch wse3 与 appliance
```
它的计时包含边界进出数据（README "Results" 段），记它打印的周期并单独记计算窗（若能分）。对照我方 `role_lu_8x8_128` 241,546。TRSM 没有社区实现，只报我方 G7 的数。

## 3. 3D stencil：官方 25-pt-stencil 与 EPCC wse-stencil
```
cd baselines/official_v2.10.0/benchmarks/25-pt-stencil     # width:8,height:8,zDim:64，迭代数与我方 T=10 对齐（它的 run.py 有 iterations 参数）
cd baselines/community/wse-stencil                          # 25-point-stencil-small.mlir，按其 compile.py 生成 CSL，网格 8×8，Z=64
```
对照我方 `stencil_col_8x8_Z64_T10` 10,564（约 1,056/步）。口径差异（25 点 vs 我方 6 邻居 Jacobi）在表里写明；若 EPCC 能生成 7 点/6 邻居版本优先用它。

## 4. WaferLLM（`baselines/community/WaferLLM*`）
GEMM n=64 / 128 f16：6,044 / 19,032（P8），GEMV 64×64 f16 238.6 已有。等我方 f16 包生成后同机再跑一遍 WaferLLM 取同一天的数。

## 5. HLRS cerebras-spmv
已完成（plaw12 9,321 / 9,403；d05 11,879 / 11,879）。SuiteSparse 三矩阵到位后再跑三次：`uv run python run.py run --mtx-file <mtx> --num-pes 64 --grid-height 8 --sync-timing --encoding resident`。
