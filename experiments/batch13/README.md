# batch13：前 4 名候选上真机，由实测选最优（2026-12-03）

**规则（所有 kernel 相同）：** 每个配置的全部候选按**同一个成本模型** `cost_dag.predict` 的预测周期排序，只去掉生成代码完全相同的设计，取前 4 名，各生成一个包。实测后取最快的那个作为该配置的结果。

**统一成本模型**（`experiments/fit_unified.py`，结果在 `fit_unified.json`）：一组载体常数 HOP=1、LINK_W=1、TASK=45（HOP_PT=5），加上各类瓦片的开销函数（稠密 tilegen 二维指令 101 + 元素/1.95、一维 34.3 + 元素/0.506；稀疏 sparse.py 原常数；GEMV matvec/add 0.16 周期/元素），在 25 个 CS-3 点上一起拟合：总 rms 对数误差 0.106（稠密 0.117、稀疏 0.100、GEMV 0.093）。之前三类 kernel 各用一套常数。统一后 Cholesky n=64 的第一名是 b=8 cyclic（56,355），排在 b=4 之前，与 batch8/9 实测一致。

| 配置 | 候选来源 |
|---|---|
| chol / lu 8×8 n=64、128 | `wc.py auto --top 4`：块大小、放置、层数、层间树/模式/偏移、载体 |
| spmv（plaw12、d05、rmat、4×4）、spmm f16 ×4 | `spmv_extract --save --topk 4`：两种重排 × extractor 与枚举的全部设计 |
| gemv f16 8×8 n=64/128/256/512、16×16 n=256 | `wc.py search gemv`：穷举（8×8）/ 局部搜索（16×16）中的前 4 棵树 |

每个配置目录里：`topk.json`（模型排名与预测周期）、`top1..4` 或 `r1..r4_*` 子目录（各一个包）、`GEN_CMD.txt`。
已生成 19 个配置 × 4 = 76 个包（west0497、dwt_512 于 12-03 用 `experiments/matrices/` 下的 SuiteSparse 文件本地生成）（`packages_hw.txt`），全部通过执行器与 lint。服务器生成：
```
python3 experiments/batch13/regen.py chol_8x8_256 lu_8x8_256 spmv_16x16_1024_plaw12
```
**跑完后：** `python3 experiments/batch13/pick_best.py <results.csv>` —— 每个配置的实测最优、它在模型里的排名、模型第一名比实测最优慢多少；写 `picked.json`。这组"模型排名 vs 实测"的对照放进论文的模型精度部分。
**运行：** role 包设 10 分钟超时；优先级 GEMV n=64 → Cholesky / LU → SpMV → SpMM → 其余 GEMV。
