# batch8：外积形式的 GEMM 类瓦片 + 直接调用（2026-12-02）

每个包有两版，由同一套工具链生成：`<name>` 是外积形式（`tilegen.GEMM_FORM = "outer"`，现在的默认），`<name>_row` 是原来的一维行形式（`WL_GEMM_FORM=row`）。两版之差就是瓦片形式的 A/B。配置与 batch2/batch3 已有 CS-3 数的包相同。
运行：`DIALECT=hw bash run_all.sh`（cs_sdk-2.10 模拟器，与 appliance 同一编译器；也可以直接上 CS-3）。生成：`python experiments/batch8/regen.py [name ...]`。

| 包 | CS-3 已有数（行形式） | 模型：行形式 → 外积 | 回答 |
|---|---|---|---|
| `tile1_gemm_1x1_n8` | — | 瓦片 3,799 → 1,179（另加单 PE 包约 840 的固定窗口） | 外积瓦片单独的速度；`v2_outer` 常数在硅片 / 2.10 上是否成立 |
| `tile1_chol_1x1_n16_b8` | — | chol + trsm + syrk 各一次 | 单 PE 上三种瓦片串起来的差 |
| `gemm_generic_cyclic_8x8_64_tiles` | 25,173（batch3） | 2.78× | 通用路径 GEMM 对官方 28,582 |
| `chol_generic_cyclic_8x8_64_tiles_taskproto` | 68,444（batch2） | 1.37× | 关键路径上只有 syrk 变快，chol / trsm 瓦片不变 |
| `chol_generic_cyclic_8x8_128_tiles_taskproto` | 200,746（batch2） | 1.56× | 对官方 173,476 能否反超（模型约 1.35） |
| `role_lu_8x8_128_v1` | 241,546（batch2b） | 1.71× | role 载体上的 gemm_sub |
| `role_chol_8x8_256` | 813,996（batch2b） | 1.85× | **未在这里生成**：单包生成超过 3 分钟，请运行 `python experiments/batch8/regen.py role_chol_8x8_256` |

模型：`cost_dag` 的 SILICON 常数，瓦片代价 `tilegen.TILE_COST = "measured"`。

## CS-3 第一轮（2026-12-03，服务器报告 `results_cs3_20261203T055850Z`；细节见 README_experiments §49）

| 包 | row | outer | 比 |
|---|---:|---:|---:|
| `role_lu_8x8_128_v1` | 240,628 | 196,978 | 1.222× |
| `tile1_gemm_1x1_n8` | 2,954 | 编译失败（`tile_tmp` 被裁剪，已修复） | — |
| `tile1_chol_1x1_n16_b8` | 12,297 | 同上 | — |
| `gemm_generic_cyclic_8x8_64_tiles` | 25,274 | 同上 | — |
| `chol_generic_cyclic_8x8_64_tiles_taskproto` | 66,369 | 同上 | — |
| `chol_generic_cyclic_8x8_128_tiles_taskproto` | 196,386 | 同上 | — |

单次运行，均通过数值检查（最大误差 7.6e-6）。2026-12-03 重新生成了全部 12 包：5 个 outer 包补上了 `tile_tmp` 声明；row 包只有循环尾独立 DSD 前进的顺序不同（语义相同），上表 row 数仍有效。

## 改了什么（细节见 README_experiments §48）
1. `tilegen`：二维语句允许"广播"操作数（只依赖外层变量的那个操作数，发成步长为 0 的 mem4d），只用于 `@fmuls(dst, vec, bcast)`（`@fmacs` 没有第三个 DSD 源）。GEMM 类内核（gemm_add / gemm_sub / gemm / gemm_nt / syrk）改为每个 k 一条二维 `@fmuls` 到瓦片级 scratch（文件级数组 `tile_tmp`，经 `localgen.Decls` 进入每个 PE 程序），再一条扁平 `@fadds/@fsubs` 到 C。
2. DSR：外积语句逐操作数决定是否扁平（T、C 为 mem1d，两个广播为 mem4d）；广播操作数在文件级 `var` 基 DSD 上原地前进、函数末尾复位，函数里只有 2 个 mem4d 对象（lint L9 通过；官方 25 点 stencil 同为 2 个 mem4d）。sim 方言（`const` 基）不原地前进。
3. `emit_df_unrolled`：瓦片计算直接调用 `tile_<name>(...)`，不经 `tile_dispatch` 的 switch（role 载体的瓦片 id 来自描述符，保留 switch）。同步接收 `SYNC_RECV` 在 batch7 已是默认。
4. 修正：池化 DSD 槽位在循环体内首次声明时会被误当作已持有（下一轮迭代可能写错操作数）；`cost()` 改用内核自己的步长（原来用上一次 emit 留下的步长或按 `b` 猜，GEMM 瓦片被按步长 (1,1) 计价）。

## 验证（本地）
`csl_tile_exec` 56 项（b=8/16 × 两种发射形式 × 全部库内核）误差 ≤ 4.8e-7，并检查文件级基 DSD 已复位；12 个包指令级执行器 / role python 打印全部对；lint 12/12 OK；regress 除 egglog 两项（本机无 egglog）外全过。
**待验证**：2.10 编译器是否接受"2 个 mem4d（其中零步长）+ 1 个 mem1d"的 `@fmuls`，以及零步长 mem4d 在硬件上的速率。
