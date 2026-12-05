# batch16：f16 SpMM 卡在 D2H 的二分定位

## 背景
batch11 和 batch13 的 16 个 f16 SpMM 包（d05/plaw12 × N=8/32，各 top-4）全部在 MEMCPY_D2H_BEGIN 超时，没有输出也没有周期。
同一套稀疏代码的 f32 SpMV（batch10/13，24 个候选 72 次全 PASS）和 batch2b 的 f32 SpMM（21,618）都正常。
host 停在 D2H 只说明结果没回来，内核没走到结尾也是同样现象。本批每个包只改一个变量，找出是哪一个触发卡死。

## 包（`hw/`，全部通过 numpy 执行器与 `wc.py check`）
都是 8×8、512²、d05，设计取自 batch13 `spmm_8x8_512_d05_N8_f16` 的 top1（nnzsnake 重排、等 nnz 切、chain 树、xp=4）。

| 包 | N | dtype | 设计 | 和对照相比改了什么 |
| --- | --- | --- | --- | --- |
| spmm_d05_N8_f16_design_xp4 | 8 | f16 | top1 | **对照**：与 batch13 卡死的包相同 |
| spmm_d05_N8_f32_design_xp4 | 8 | f32 | top1 | 只改 dtype |
| spmm_d05_N8_f16_design_xp1 | 8 | f16 | top1，xp=1 | 只改 x 的分段数（不分段） |
| spmv_d05_N1_f16_design_xp4 | 1 | f16 | top1 | 只改 N（SpMV；f16 稀疏核此前从未上机） |
| spmm_d05_N8_f16_plain_chain_xp1 | 8 | f16 | 均匀切、不重排、csr、chain、xp=1 | 不走 design 路径（batch2b 的老路径） |

## 怎么跑
1. **先在 SDK 2.10 模拟器上跑**（与 batch14 的模拟器流程相同），每包设周期上限；卡住的包请导出模拟器的 PE 状态/trace，告诉我哪些 PE 没走到最后一条指令、停在哪条（`prog.json` 里的指令序号）。
2. 再在 CS-3 上跑，运行超时设 300 秒；能出结果的包重复 3 次报告中位数。
3. f16 包的数值检查请用相对误差或逐步 f16 舍入的参考：`expected_store.json` 是按 f32 算的，1e-4 的绝对门槛不适合 f16。

## 怎么读结果
- 只有对照卡：看哪个单变量包能跑通——f32 能通 → f16 路径；xp1 能通 → x 分段的 f16 收发；N1 能通 → N>1 的 f16 打包；plain 能通 → design 路径。
- 对照在模拟器上也卡：直接用 trace 定位，不必再上机。

结果目录：`experiments/batch16/results_<sim|cs3>_<UTC 时间戳>/`。
