# sim6 基线：同一台模拟器上跑基线（2026-12-01）

口径：与我方包同一 SDK 模拟器、同一 cslc；每个基线记它自己打印的周期窗（和真机账本一样，两个窗分列，不混）。所有命令都是各仓库自带的模拟器路径，没有新写的东西；除 §1 外都只在本地源码里核对过命令，未在模拟器上跑过。

## 1. 官方 csl-examples（Cholesky / SUMMA GEMM / GEMV）
```
cd baselines && RUN_TARGET=sim bash run_all.sh          # official_timed/（v1.4.0 方言）→ results/baselines_sim.csv
```
`packages.txt` 已有 P=8 的 n=64/128/256（GEMV 到 512）。若服务器的 SDK 不是 1.4.0 而 v1.4.0 方言编不过，改 `RUN_TARGET=hw`（official_timed_v2.10，无 `.fabric_color`）——build.sh 一样是 `cslc … && cs_python run.py`，没有 cmaddr 就是模拟器。

## 2. WaferLLM MeshGEMM / MeshGEMV（f16，对 C 组 GEMM f16 与 E 组 GEMV）
```
cd baselines && WLLM_MODE=sim bash run_waferllm.sh gemm     # 8x8 64^3 / 128^3（MeshGEMM/run_sim.sh）
cd baselines && WLLM_MODE=sim bash run_waferllm.sh gemv     # 8x8 64 / 512（MeshGEMV/run_sim.sh）
WLLM_SINGLE=1 …                                             # 单次迭代窗（与我方包同窗）；默认是它自己的稳态窗
```
记 `Mean cycle count` / `Max Cycle count` / `max rel err`，两个窗分列。真机账本：GEMM 6,044 / 19,032，GEMV n=64 238.6、n=512 1,752.3——模拟器数与这些的比值就是 §7 "模拟器可信度"段的第二列。

## 3. CereSpMM csr_fp16（对 C 组 SpMM f16 六包）
```
cd baselines/community/CereSpMM/csr_fp16
./format <repo>/experiments/batch3/matrices/d05_512.mtx 8 8 1 && python add_padding.py 1
# commands_wse2.sh 是它的模拟器脚本；把 --arch=wse2 改 wse3、params 改 h:8,w:8,Mt:8,Kt:8,Nt:{8,16,32}，fabric-dims 15,10
cslc --arch=wse3 ./layout.csl --fabric-dims=15,10 --fabric-offsets=4,1 --params=h:8,w:8,Mt:8,Kt:8,Nt:8,MAX_META_LEN:<format 输出>,MAX_PTR_LEN:<format 输出> --memcpy --channels=1 -o out
cs_python run.py --name out
```
plaw12 矩阵同样（`plaw12_512.mtx`）。记 bcast / compute / reduce 与总周期，compute 取关键路径 PE。`MAX_META_LEN` / `MAX_PTR_LEN` 用 `format` 打印的值（真机那次的 `appliance_compile.py` 里有同样两个参数，照抄）。

## 4. 社区 LU（对 D 组 `role_lu_8x8_256` 与 `role_lu_8x8_128_v1`）
```
cd baselines/community/Matrix-algorithms-in-cerebras/lu_factorization/many_elements_per_pe
./command.sh 128 8 ; ./command.sh 256 8          # 它的 command.sh 本来就是模拟器（cslc --arch=wse2 + cs_python）；改 --arch=wse3
```
它的计时含边界进出数据（README "Results"），照它打印的记，能分出计算窗就单独记。

## 5. HLRS cerebras-spmv（对 SpMV：plaw12 / d05）
```
cd baselines/community/cerebras-spmv
uv run python run.py run --mtx-file <repo>/experiments/batch3/matrices/plaw12_512.mtx --num-pes 64 --grid-height 8 --sync-timing --encoding resident --simulator
```
`run.py` 自带 `--simulator`（结果前缀 `sim_single`，与真机分开存）。真机 9,321 / 11,879。

## 6. 官方 25-pt stencil 与 EPCC wse-stencil（对 `stencil_col_8x8_Z64_T10`）
```
cd baselines/official_v2.10.0/benchmarks/25-pt-stencil && bash commands.sh      # width:8,height:8,zDim:64，iterations 10；其 commands.sh 就是模拟器
cd baselines/community/wse-stencil && python compile.py 25-point-stencil-small.mlir   # 生成 CSL 后同上编译运行，网格 8×8，Z=64
```

## 7. Tungsten Labs SDK 三个方程（对 A 组）
Tungsten 的 SDK 自带模拟器（`experiments/README_experiments.md` 表 §1），按它 README 的 `heateq9pt` / `gray-scott` / `swe` 示例跑 8×8、与我方 A 组同瓦片同 T。真机账本 7,724 / 15,816 / 24,522 每步。Tungsten 的源码与结果不随包分发。

## 结果文件
`baselines/results/baselines_sim.csv`（官方）、`baselines/results/waferllm.csv`（WLLM_MODE=sim 的行 window 列写 sim）、其余手记到 `experiments/sim6/results_v1/baselines_sim_manual.csv`（code, matrix, n 或 Nt, cycles, window）。
