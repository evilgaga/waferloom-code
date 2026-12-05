# batch19：用修复后的生成器重新生成 f16 SpMM top-4（CS-3）

## 背景
batch16 定位并修复了 f16 稀疏包的缺陷：f16 fabric 传输要求缓冲区从偶数 half 元素偏移开始，存储分配器在奇数长度的稀疏元数据之后没有保证这一点（batch11/13 的 16 个包"卡在 D2H"就是这个原因）。修复在 `compiler/emit_interp.py`（Store 对齐）和 `compiler/gen_lean.py`（f16 稀疏缓冲区按 2 个 half 对齐），回归测试 `tests/test_sparse_fp16_alignment.py`。服务器的修复已合并进本地代码（与 12-04 的 buffered blocking send / 段合并改动并存，测试通过）。
**batch13 的 SpMM 包作废**（用的是有缺陷的生成器）。

## 包（`hw/<config>/top1..4`，20 个，全部通过 numpy 执行器与 lint）
与 batch13 相同的四个配置、相同的选择方式（cost_dag.predict 的 top-4，只去掉完全相同的设计）：

| 配置 | 模型预测 top1..4（calib2） | 候选 |
|---|---|---|
| d05 N=8 | 16,079 / 16,181 / 16,508 / 16,520 | top1 枚举（xp=4）；top2–3 提取器 xp=2；top4 提取器 xp=1 |
| d05 N=32 | 24,347 / 25,025 / 25,508 / 26,516 | 同上结构 |
| plaw12 N=8 | 8,692 / 8,818 / 9,205 / 9,675 | top1 枚举 xp=4；其余提取器 xp=2/1 |
| plaw12 N=32 | 14,343 / 14,343 / 15,021 / 15,021 | top1 提取器嵌套树 xp=4；top2 枚举 |

注意：batch16 真机上同一设计 xp=1（14,967）比 xp=4（17,315）快 16%，模型对 x 分段的代价有偏差；top-4 里含 xp=1/2 的候选，这批正好检验模型排序。

## 怎么跑
CS-3，按 batch16 的流程：每个候选 3 次独立冷会话，报告所有 PE tsc 最大值的中位数。数值检查用逐步 f16 舍入参考（`batch16/repair_*/validate_fp16.py`），不用 1e-4 绝对门槛。
结果目录：`experiments/batch19/results_cs3_<UTC 时间戳>/`。跑完用 `python3 experiments/batch13/pick_best.py <results.csv>` 汇总。

## 用途
论文 Table 4 的 SpMM 四行（对 CereSpMM 同精度 f16）；以及 7.3 节"模型排名 vs 实测"。
