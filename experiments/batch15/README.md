# batch15：提取器 vs 枚举最优，SuiteSparse 真实矩阵（论文 7.3）

## 目的
batch3 在合成矩阵（plaw6、plaw24）上测过"闭包提取找到枚举轴之外的更好点"：提取器 5,903 对枚举 6,688（1.13×）、11,204 对 11,846（1.06×）。
论文 7.3 里三个 SuiteSparse 矩阵的数字一直是草稿（west0497 8,120 对 8,760 等），本批把它们换成真机数。

## 设置
与 batch3 相同：8×8，SpMV（N=1），f32，**不重排**（reorder=none），每个矩阵一对包：
- `extracted`：`spmv_extract.py` 从等式闭包提取的最优设计（切点 + 每列 xp + 嵌套归约树）；
- `enumerated`：枚举搜索（chain/binary 树 × 均匀/等 nnz 切 × xp）的最优设计。
设计文件在 `designs/`（west0497、dwt_512 与 batch13 的 extract.json 相同；gre_512 新提取）。矩阵文件在 `experiments/matrices/`。

| 矩阵 | 规模 | 提取器 模型（calib2） | 枚举 模型 | 提取器的树 |
| --- | --- | --- | --- | --- |
| west0497 | 497²，1,721 个非零 | 5,387 | 7,640（chain） | `[[0,1],[2,[[3,[4,5]],[6,7]]]]` |
| dwt_512 | 512²，pattern 对称 | 9,347（chain） | 13,920（chain） | 同为 chain，差在切点和 xp |
| gre_512 | 512²，1,976 个非零 | 3,252 | 5,812（binary） | `[[[[0,1],2],3],[4,[[5,6],7]]]` |

（重排 nnzsnake 后两边几乎打平，与 batch3 的结论一致，本批不测。）

## 包
`hw/` 下 6 个包，全部通过 numpy 执行器与 `wc.py check`。
- dwt_512 是 pattern 矩阵，非零值取 1。
- west0497 的元素最大到 6.9×10⁵，f32 下绝对误差约 3×10⁻²（相对约 5×10⁻⁸）；数值检查请用相对误差，不要用 1e-4 绝对门槛。

## 运行
CS-3，按 batch8 的真机流程（编译 → 运行 → 数值检查，PE cycles 取最大值），每个包 3 次报告中位数；同一矩阵的一对包在同一轮里连续跑。
结果目录：`experiments/batch15/results_cs3_<UTC 时间戳>/`。

## 重新生成
```
python3 spmv_extract.py --grid 8x8 --n 512 --pattern mtx:experiments/matrices/gre_512.mtx --N 1 --save experiments/batch15/designs/gre_512.json
python3 wc.py gen spmv --grid 8x8 --n 512 --pattern mtx:experiments/matrices/gre_512.mtx --N 1 --dtype f32 \
    --design experiments/batch15/designs/gre_512.json:extracted:none --arch hw --out experiments/batch15/hw/spmv_extracted_8x8_512_gre_512
```
（enumerated 把 `:extracted:` 换成 `:enumerated:`；west0497 用 `--n 497`。）
