# batch18：应用每步开销的拆分 + 新 lowering 的第一轮测量（SDK 2.10 模拟器）

## 背景
batch17 模拟器：heat 4×6 t2 我们每步约 733 周期、Tungsten 约 251；SWE 8×8 t1 约 1,575 对 489。差距是每步的常数项（heat 瓦片从 t4 到 t8，每多一个格点只多约 12 周期）。代价模型预测 heat 每步约 85，漏掉了这部分。

## 本批改了什么（编译器本身，不是手调）
1. **buffered blocking send**（`compiler/emit_interp.py`，`SEND_BUF_WORDS=16`）：不超过 16 个字的发送一律是阻塞的内存→fabric 搬运（循环内也一样）。它只需写进两 PE 之间的 fabric 缓冲、不依赖接收方，所以不会互等；阻塞也意味着不占 microthread、不挂完成任务、没有缓冲区 WAR 冒险。halo 发送全部落在这一类。
2. **合并无需等待的段边界**（`compiler/emit_df_unrolled.merge_trivial`）：静态跟踪未完成的异步位，边界处没有要等的就和下一段合并。结果：一个时间步是一段直线代码（SWE 8×8 t1 的 PE 程序从 17 段变成 2 段）。
16 字的缓冲容量是假设，本批在模拟器上验证（卡死 = 假设不成立，请报告是哪个包）。

## 包（`hw/`，64 个，全部通过 numpy 执行器与 lint）
4 个配置 × 2 个 T × 4 个变体 × 2 种方言（按 batch14/17 的做法选 2.10 模拟器能编译的那个）：

| 配置 | T |
|---|---|
| heateq9pt 4×6 t2 | 30、60 |
| swe 8×8 t1 | 50、100 |
| grayscott 2×2 t4 | 10、20 |
| heateq9pt 8×8 t8 | 30、60 |

| 变体 | 内容 | 数值检查 |
|---|---|---|
| base | batch17 的 lowering（`WL_SEND_BUF_WORDS=0`：异步发送+完成任务） | 应通过 |
| new | 今天的 lowering（上面两项） | 应通过 |
| nocomp | new 去掉 tile 计算 | **结果必然错**，只看周期（代价模型标定用） |
| nocomm | new 去掉所有收发 | **结果必然错**，只看周期（代价模型标定用） |

## 怎么跑
与 batch17 C1 相同（SDK 2.10 模拟器，每个包 1 次即可：模拟器是确定性的）。报告每个包的 max-PE tsc 周期和数值检查结果（nocomp/nocomm 的失败是预期的）。
结果目录：`experiments/batch18/results_sim_<UTC 时间戳>/`。

## 跑完后
- new 对 base：今天两项改动的收益；
- T 与 2T 之差：稳态每步周期；
- nocomp / nocomm：每步的通信、计算、调度三项，拟合进代价模型（cost_dag 的段与同步开销项），之后搜索才能看到 halo 形式和数据布局的差别。
