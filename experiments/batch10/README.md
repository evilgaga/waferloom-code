# batch10：主表所有 kernel 用完整工作流重新生成（2026-12-03）

**为什么：** 审计主表（Table 3 / 图 7）每个结果的来源时发现，多数包是手工固定了参数（b=8、bine 树、v1 协议、手选的 SpMV 选项），
或者是在瓦片修复（outer 外积、tile_tmp、成本公式）之前生成的。batch10 把每个 kernel 都交给搜索入口决定，不再手工固定任何选择。
每个包目录里的 `GEN_CMD.txt` 记录了确切命令和搜索决定的内容；`auto.json` 记录了稠密 kernel 的候选排名。

## 审计结果（旧包 → 新包）

| Kernel | 主表旧包 | 不规范之处 | batch10 包 | 搜索选出的结果 |
|---|---|---|---|---|
| Cholesky n=64 | chol_generic_cyclic_8x8_64_tiles_taskproto | b=8、cyclic 手工固定 | chol_8x8_64/unrolled | b=4，mirror_band，2D |
| Cholesky n=128 | chol_generic_cyclic_8x8_128_tiles_taskproto | 同上 | chol_8x8_128/unrolled | b=8（b=4 的展开程序放不进 PE），mirror_band |
| Cholesky n=256 | role_chol_8x8_256 | b=8 手工，未搜索 | chol_8x8_256（**服务器生成**） | — |
| LU n=128 | role_lu_8x8_128_v1 | v1 协议，b 手工，旧版瓦片 | lu_8x8_128/unrolled + /role | b=8，cyclic；展开程序放得下 → 展开为首选，role 一并给出 |
| TRSM n=128 | 手工 b=8 | 未搜索 | trsm_8x8_128（**服务器生成**） | — |
| GEMM n=64 | gemm_generic_cyclic_8x8_64_tiles | b=8、2D 手工 | gemm_8x8_64/unrolled | b=8，cyclic，**c=2（2.5D）** |
| GEMM n=128 | role GEMM + stagger | 手工 | gemm_8x8_128（**服务器生成**） | — |
| GEMM (MeshGEMM) | col3 专用发射器 | 不是通用工作流，无法用搜索入口重现 | 未重新生成 | 待作者决定 |
| GEMV 64 f16 | gemv_bine_8x8_64_f16_taskproto | 树固定为 bine | gemv_8x8_64_f16 | 归约树搜索重新运行，结果与已存的搜索记录一致 |
| SpMV plaw12 / d05 | spmv_auto_…_binary_snake_nnz | 选项手工给出 | spmv_8x8_512_{plaw12,d05} | spmv_extract 的抽取设计（nnzsnake） |
| SpMM / SDDMM / SpGEMM | batch5 等 | 瓦片修复前生成 | {spmm,sddmm,spgemm}_8x8_512_plaw12 | 语句前端 + 生成的语句核 |
| 3D Jacobi | stencil_col_8x8_Z64_T10（batch2b） | 修复前生成 | stencil_col_8x8_Z64_T10 | 列映射 |
| heat / Gray-Scott / SWE | sim6 | 修复前生成 | 各自 hw 版 + `_sim` 版 | kernel-form auto（DSR 预算下选择） |

工作流本身的两处改动（为了让入口真正"端到端"）：
- `layering.RANK` 从 "lean" 改为 "silicon"：候选按用九个 CS-3 稠密点拟合的常数排名（cost_dag.SILICON，rms 0.119）。
- `wc.py auto` 新增 `--dtype`、`--no-check`（跳过每个候选的 numpy 检查；最终包仍由执行器检查），GEMM 的 role 程序自动加两轴 stagger。
- `wc.py gen gemv --tree searched` 修复了一个 `json` 局部导入错误。

**注意：** GEMM n=64 选中了 2.5D（c=2）。layering.py 的旧注释记录过 calib2 高估 2.5D 的收益，所以这一项在 CS-3 上要和 2D 对照一次
（旧包 gemm_generic_cyclic_8x8_64_tiles 即 2D b=8）。

## 运行
```
python3 experiments/batch10/regen.py trsm_8x8_128 gemm_8x8_128 chol_8x8_256    # 每个超过 3 分钟，需在服务器生成
bash experiments/batch10/run_all.sh                                               # 用 batch8 的 CS-3 流程
```
`*_sim` 三个包在 SDK 模拟器上运行（与 Tungsten 同为模拟器）。
