# sim7 基线命令（同一模拟器；2026-12-01）

每条都是对应仓库自带的路径，只改到我方配置；除标注外都只在本地源码里核对过，没有跑过。记各自打印的周期和窗。

## R 归约原语（对 `allreduce_*`）

**CereBench chain / XY two-phase（Tungsten，`baselines/community/CereBench/src/{chain,xy2phase}-allreduce/`）**：它的 `commands` 就是 16×16、B=256（`W=16 H=16 B=256 SX=4 SY=4`），用 Tungsten 工具链 `make build-run ARCH=sdr …` 然后 `run_5_timings.sh`，指标 `global_cycles`（`results_to_csv.py`）。服务器上有 Tungsten SDK（跑过三个方程 stencil）。对我方 `allreduce_*_16x16_B256`。Tungsten 的源码和结果不随包分发。

**CereBench ring（CSL，`ring-all-reduce/`）**：`make compile run WIDTH=8 HEIGHT=8 TENSOR_SIZE=256 FABRIC_DIMS=15,10`。它没有片上计时，只能按行归约（每行独立），逐元素 data task。要比周期得像 `baselines/patch_timing.py` 那样给它加 tsc（start 在 `compute()`，end 在 `exit_task`），否则只记正确性。对我方 `allreduce_*_8x8_B256`（我方是整网格 X-Y，它是单行，口径差异写明）。

**SpaDA 集合通信（`baselines/spada/samples/spatial/collectives/`）**：编译器生成的 allreduce，有 `twophase_allreduce_2D.sptl`（两阶段链 + 多播广播）、`allreduce_2D.sptl`、`tree_reduce_2D.sptl`、`chain_reduce_2D.sptl`，参数 NX, NY（分组数）、SX, SY、K（每 PE 元素数）：
```
cd baselines/spada && pip install -e .
WSE_ARCH=wse3 sptlc samples/spatial/collectives/twophase_allreduce_2D.sptl out_ar2d --param GX=4 --param GY=4 --param SX=4 --param SY=4 --param K=256
cs_python spada/runtime/runtime.py out_ar2d a_in.npy        # a_in: (16,16,256) f32；周期在 perf_cycles.npy（它自带的 cycle-counter 插桩）
```
8×8 用 GX=GY=2、SX=SY=4。参数名以 `.sptl` 头部注释为准。

**HPDC'24（Luczynski 等）**：开源代码不在 `baselines/` 里，只引用其模型；若要跑，仓库地址见论文。

## S 3D 7 点列 stencil（对 `stencil_col_8x8_Z64_T2` 与已有 `_T10`）

**官方 `7pt-stencil-spmv`（`baselines/official_v2.10.0/benchmarks/7pt-stencil-spmv/`）**，单次 spmv 的 tsc 窗（max end − min start）：
```
cslc ./src/layout.csl --arch wse3 --fabric-dims=15,10 --fabric-offsets=4,1 --params=width:8,height:8,MAX_ZDIM:64 --params=BLOCK_SIZE:2 \
  --params=C0_ID:0 --params=C1_ID:1 --params=C2_ID:2 --params=C3_ID:3 --params=C4_ID:4 --params=C5_ID:5 --params=C6_ID:6 --params=C7_ID:7 --params=C8_ID:8 \
  -o=out --memcpy --channels=1 --width-west-buf=0 --width-east-buf=0
cs_python ./run.py -m=8 -n=8 -k=64 --latestlink out --channels=1 --width-west-buf=0 --width-east-buf=0 --zDim=64 --run-only
```
它一次 spmv = 我方一次时间步；我方 `_T2` 的窗含两步（`stencil_col` 的循环体是两步 u→tmp→u），除以 2 比。

**GLOW `stencil_3d_7pts`（`baselines/community/GLOW/csl_gmg_with_conv/`）**：`commands_vcycle_wse3.sh` / `compile_and_run_wse3.py`，SDK 1.4.0 方言；它的 7 点核在 V-cycle 里，单独计时要看 `run_gmg_vcycle.py` 的分段 tsc。能分出 7 点那段再记。

**EPCC wse-stencil diffusion（编译器，`baselines/community/wse-stencil/`）**：`diffusion-small.mlir` 是 7 点 3D 扩散，域 `[-4,100]x[-4,100]x[-4,704]`；复制一份把域改成 8×8×64（三处 `stencil.field` 类型和 `time_M`），再 `./driver.sh diffusion-8x8x64`（driver 做 xdsl→cslc→模拟器三步，`timings.py` 读周期）。

**SpaDA laplacian（编译器）**：
```
cd baselines/spada
python -m spada.cli.gt4py_to_spatial samples/stencils.py 8,8,64 out_lap --function-name laplacian
WSE_ARCH=wse3 sptlc out_lap/laplacian.sptl out_lap_csl --param I=8 --param J=8
cs_python spada/runtime/runtime.py out_lap_csl in_field.npy     # in_field (8,8,64)；perf_cycles.npy
```
laplacian 是 7 点（6 邻 + 中心）但系数不同于我方 Jacobi 平均；每点 fmacs 数相同，写明。

## M SpMV（Matrix Market）

**官方 `spmv-hypersparse`（`baselines/official_v2.10.0/benchmarks/spmv-hypersparse/`）**，任意 .mtx，`run.py` 不带 `--run-only` 时自己调 `preprocess.py` 算 `max_local_nnz` 等参数并编译：
```
cs_python ./run.py --num_pe_cols=8 --num_pe_rows=8 --latestlink out --channels=1 --width-west-buf=0 --width-east-buf=0 --arch wse3 \
  --infile_mtx=<repo>/experiments/batch3/matrices/d05_512.mtx          # 再跑 plaw12_512.mtx 和 experiments/sim7/matrices/rmat_512.mtx
```
它的窗是单次 spmv 的 tsc（max end − min start），和我方一样。README 说它要求 1 基索引、建议先用 `util/analyze.cpp` 做负载均衡重排；不重排和重排各记一次（重排后相当于它也做了我方 nnzsnake 那一步）。

**HLRS cerebras-spmv**：已有 d05 / plaw12 真机数（11,879 / 9,321），补 rmat：
```
cd baselines/community/cerebras-spmv && uv run python run.py run --mtx-file <repo>/experiments/sim7/matrices/rmat_512.mtx --num-pes 64 --grid-height 8 --sync-timing --encoding resident --simulator
```

## H 2D 9 点 stencil（对 `heateq9pt_8x8_t8_T10`）

**Belli `box2d-1r`（`baselines/community/thesis_25_belli/src/wse/1r-box2d/`）**，9 点 box、半径 1、tsc 窗（`parse_tsc`，max over PEs）：
```
cd baselines/community/thesis_25_belli/src/wse/1r-box2d
kernel_dim_x=8 kernel_dim_y=8 inp_rows=64 inp_cols=64 iterations=10 arch=wse3 bash commands.sh
```
`1r-star2d` 同样命令是 5 点版（对我方 stencil5 包 `stencil5_8x8_64_T10_tiles`，batch2 数在服务器账本）。它的系数是常数模板，我方 heat 是 9 点加权平均，每点乘加数相同。无 LICENSE 文件，只比不分发。

## 结果文件
`experiments/sim7/results_v1/baselines_sim7.csv`：code, config, cycles, window（单次 / T 步 / 稳态）。
