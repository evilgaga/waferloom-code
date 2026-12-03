# batch 3：服务器侧步骤（2026-11-28）

## 1. B4 GEMM 后备（已生成，`experiments/batch3/hw/`）

| 包 | 模型（lean） | 执行器 | 用途 |
|---|---|---|---|
| `gemm_generic_cyclic_8x8_64_tiles` | 18,360 relay / 13,480 flood；segments 18 色，prog 44 | 5.7e-06 | 展开载体的 GEMM，没有 role 的两轴 fabin 并发；A1 错峰失败时的 GEMM 硅片数 |
| `gemm_generic_cyclic_8x8_128_tiles` | 110,448 / 102,560；prog 228 | 1.7e-05 | 同上，对 WaferLLM P8 n=128 19,032 / 官方 144,952 |

两包与 A1 的三个 stagger 包一起排；展开载体的 GEMM 若也错，撕裂就不限于 role 的协议形态。

## 2. B1 稀疏外部基线：同矩阵

矩阵导出在 `experiments/batch3/matrices/`：`plaw12_512.mtx`（6,367 nnz，最长行 511）、`d05_512.mtx`（13,478 nnz，最长行 40），`x_512.npy` 是我们包用的 x（`default_rng(1)`）。这两个矩阵就是 `spmv_auto_8x8_512_plaw12_*` 与 `spmv_csr_8x8_512_d05_binary` 用的（`sparse.sparse_matrix(512, spec, seed=0)`）。

### 2a HLRS cerebras-spmv（f32，同精度，首选）

```
cd baselines/community/cerebras-spmv
uv run python run.py run --mtx-file <repo>/experiments/batch3/matrices/plaw12_512.mtx --num-pes 64 --grid-height 8 --sync-timing
uv run python run.py run --mtx-file <repo>/experiments/batch3/matrices/d05_512.mtx    --num-pes 64 --grid-height 8 --sync-timing
```
各再加 `--encoding resident`（它的几种编码模式都跑一遍，取最好的作基线；记录每种）。口径：它的 `--sync-timing` 计时窗，与我们 run.py 的 tsc 窗口对照时写明。

对应我方包（已在 batch2 测过，直接引用数）：plaw12 → `spmv_auto_8x8_512_plaw12_binary_snake_nnz` 7,238（coo，snake+nnz 切）；d05 → `spmv_csr_8x8_512_d05_binary` 12,383。

### 2b 官方 spmv-hypersparse（f32）

`baselines/official_*/benchmarks/spmv-hypersparse`：按其 README 的 host 脚本喂同一个 .mtx（它要求的是 CSR/COO 的 host 预处理，x 用 `x_512.npy`），8×8 PE。记录它的 y "列车"分段参数。

### 2c CereSpMM（f16，只做 SpMM 对照，精度不同要标明）

代码在 `baselines/community/CereSpMM/`（github.com/AnonymousSC2026/CereSpMM，commit a0b420c，见 `baselines/SOURCES.txt` 第 19 行）；"无公开工件"的是 Shah/Becchi/Di arXiv 2604.27985，别混。

CereSpMM 是 SpMM（B 稠密 N 列），fp16。对照我方 SpMM 包 `spmm_csr_8x8_512_d05_N8_binary` 21,618（f32，N=8）：
```
cd baselines/community/CereSpMM/preprocessing && gcc -O2 -o format format.c
./format <repo>/experiments/batch3/matrices/d05_512.mtx 8 8 1      # 8x8 PE 网格
cd ../csr_fp16 && 按 commands_wse2.sh 改 --arch=wse3、h:8,w:8、Nt 对应 N=8，cs_python run.py
```
f16 对 f32 的比较只能作参考；我方 f16 稀疏核**未实现**（瓦片核的 store 是 f32 数组，f16 要单独的数组与内核，估一天），论文里若引用要标 "f16 vs f32"。

## 3. 结果登记

`experiments/batch3/results_hw.csv`：包名、cycles、计时窗、精度、矩阵、运行两次的差。

## 4. B2 搜索主张的硅片证据（第一批：合成矩阵，未重排）

新接口：`python spmv_extract.py --pattern <p> --save d.json` 把提取器最优与枚举最优（每种 reorder 各一）存成 JSON；`python wc.py gen spmv --design d.json:extracted:none` 按显式设计（切点 + 每列 xp + 嵌套归约树）生成包（`sparse.build_spmv_design`）。设计文件在 `experiments/batch3/designs/`。

模型筛选（8×8 n=512，calib2）：reorder=nnzsnake 时提取器与枚举全部打平（I4 预处理把块均衡掉了）；未重排时提取器赢：plaw:6 5,800 vs 6,474（−10.4%，树 `(((0,1),2),(3,(4,((5,6),7))))`，列切 [0,38,96,163,…] 对枚举的 [0,62,128,199,…]）、plaw:24 10,673 vs 11,569（−7.7%）、plaw:12 7,800 vs 7,927（−1.6%）、mix 差 <1.5%。

包（都过执行器与 lint，同 x、同计时窗）：`spmv_{extracted,enumerated}_8x8_512_plaw6`、`spmv_{extracted,enumerated}_8x8_512_plaw24`。每包跑 3 遍。判决：至少一对的硅片差距 > 运行间噪声，且方向与模型一致 → "闭包提取找到枚举轴之外的更好点"成立（树是混合链/二叉，没有任何枚举轴能命名它）。

真实矩阵（SuiteSparse）这边下载不了（代理拒绝 sparse.tamu.edu）：请在服务器上取 3 个 512–2048 行、行度不均的矩阵（候选 `west0497`、`gre_512`、`bcsstk04`/`bcsstk05`、`dwt_512`），放到 `experiments/batch3/matrices/`，我这边 `--pattern mtx:<file>` 走同一条路。
