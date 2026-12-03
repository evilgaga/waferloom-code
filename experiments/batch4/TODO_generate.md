# batch 4 待生成（这边做，生成后追加到 packages_hw.txt）

| 项 | 包 | 工作量 | 目的 |
|---|---|---|---|
| f16 瓦片核 | 已生成（G4b）。`localgen.kernel_library` 的 f16 文本替换覆盖 tilegen / kernelgen 内核；`sparse.build_spmv` 与 `wc.py gen spmv` 加了 `--dtype` | 完成 11-30 | GEMM 对 WaferLLM、SpMM 对 CereSpMM 同精度 |
| WaferLLM GEMV 树 | 已生成（G4c）：`twolevel2` 就是 `reduce_tree.twolevel` 里的 WaferLLM 两级树 | 完成 11-30 | 392 对 238.6 的差距归因：树的选择 vs 载体协议 |
| 规模点 | `role_chol_8x8_512`、`role_lu_8x8_256` | 1 小时 + 镜像 | 摊薄曲线第四点 |
| 真实矩阵 | `spmv_{extracted,enumerated}_8x8_<mtx>` ×3 | 服务器放 .mtx 后 1 小时 | 搜索主张在真实矩阵上 |
