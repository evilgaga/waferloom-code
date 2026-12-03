# batch 2 — 载体改成手写形式（2026-11-25）

对照 `csl-examples/benchmarks/cholesky/pe.csl` 找到的三处差别，全部已改为默认；每处都留了 A/B 开关。

| 改动 | 之前（batch 1 v2） | 现在 | A/B 开关 |
|---|---|---|---|
| H 块核 DSD | 每条向量语句现造 2–3 个 DSD（`tile_gemmnt_b8` 里每条 `@fmacs` 前三个 `@increment_dsd_offset`） | 每个操作数在偏移可知的层级造一次，循环里只 `@increment_dsd_offset` 一次；dst==src 共用；长度随循环变时才 `@set_dsd_length`（`tilegen.EMIT_FORM="hoisted"`） | `--materialised` |
| D 段协议 | 完成任务 → `@activate(step)` → `advance` 任务 → switch → `seg_k` | 完成任务自己判掩码、直接调 `advance_fn()`；等待已满足时 `seg_k` 直接调 `seg_{k+1}`（链深 ≤8，再用一次激活卸栈）；调用图无环（`emit_df_unrolled.PROTOCOL="direct"`） | `--task-protocol` |
| S 多播下沉 | relay（每跳落地再发） | segments（穿透静态路由 + 运行时队列重绑）为 `gen chol/dag` 默认 | `--mode relay` |

验证：`compiler/csl_tile_exec.py` 直接执行发射出来的块核 CSL 文本（解析 `@increment_dsd_offset/@set_dsd_length/@fmacs…` 这一小子集），和 IR 解释器比对——LIBRARY 全部 11 个核 × b∈{8,16} × 两种发射形式，最大差 <1e-3（`python compiler/csl_tile_exec.py`）。46 个包全部过指令级 numpy 执行器和 csl_lint。模型预测不变（协议和发射形式不在模型里，这正是要测的常数）。

## 包（`packages_hw.txt`，上机顺序建议从小到大）

1. `tile1_chol_1x1_n{8,16}`、`tile1_lu_1x1_n16` ± `_materialised`：单 PE 一次块核调用。v1 测得 chol n=8 为 3,606 周期，模型 1,542——H 一项能收回多少。
2. `pingpong_chol_1x2_n16` ± `_taskproto`：两个 PE 之间一次传输（potrf → trsmrt），D 一项每段省多少。
3. `line_gemm_1x8_n64` ± `_relay`：1×8 线上的行多播，S 一项每跳省多少。
4. `chol_generic_cyclic_8x8_{64,128}_tiles` ± `_taskproto` / `_materialised` / `_relay`：整体，对 batch 1 v2 的 70,889 / 206,769 和官方 32,613 / 173,449。
5. `gemv_bine_8x8_64_f16` ± `_taskproto`：最快的树（v2 392）上协议 D 的效果；WaferLLM 238.6，min-PE 下限 205。
6. `stencil5_8x8_64_T10_tiles` ± `_taskproto` / `_materialised`：v2 12,478，手写 11,173。

每个包 `cd DIR && bash build.sh`；`run.py` 打印 `max abs error over expected blocks` 和 `cycles: max/min | model`。结果请填到 `results_v1/results_hw.csv`（列同 batch1），我据此重拟合块核常数和 SEG。

## 没改的（下一版载体）

- 步同步结构本身（lookahead=1，队列 6 个）；GEMV 的启动窗口约 200 周期；块核里 sqrt/除法标量循环。

## 角色程序（`experiments/batch2/hw/role_*`，2026-11-26）

同一套块方程的**参数化**发射：每个 PE 同一份 `pe.csl`（参数 px, py），运行时按 (px, py, l) 算自己的 op（带步长的 owner 循环）、按 host 写入的每层描述表（`desc`，i16，O(层数)）收发。代码量与 n 无关。协议 v2：下一层第一个子步的接收在本层 op 之前就发出（落地槽按层奇偶双缓冲）；`_v1` 只有逐子步 WAIT-all，作 A/B。

| 包 | pe.csl 行数 | desc words/PE | store words/PE | 层 / 子步 / 排空(max PE) | 模型（calibration_v2，等价展开调度） | 对照 |
|---|---|---|---|---|---|---|
| `role_chol_1x2_16` (+`_v1`) | 447 | 21 | 576 | — | — | 先编这个：两个 PE、一次传输 |
| `role_chol_8x8_64` (+`_v1`) | 447 | 237 | 576 | 22 / 20 / 12 | 34,905 | 展开版 `chol_generic_cyclic_8x8_64_tiles`（16 类 7,038 行） |
| `role_chol_8x8_128` (+`_v1`) | 447 | 570 | 1,408 | 46 / 44 / 15 | 108,722 | 展开版 n=128（64 类 33,089 行） |
| `role_chol_8x8_256` | 447 | 1,450 | 3,840 | 94 / 92 / 15 | 435,974 | 展开版生不出来 |
| `role_lu_8x8_128` (+`_v1`) | 433 | 645 | 1,664 | 46 / 30 / 6 | 113,811 | — |
| `role_gemm_8x8_128` (+`_v1`) | 283 | 549 | 1,664 | 16 / 16 / 0 | 123,733 | — |

**消息打包 + WAITM（2026-11-26 中午）**：传输单位从"块"改成"消息"——同一层里一个 PE 在同一个色上要发的所有块合成一条传输（多于一块时先拷进行/列发送缓冲区，单块原地发），接收方落到一段连续槽位，描述表里每个块记"消息里第几块"。同色串行化消失后子步数降到和层数同量级：chol n=256 从 179 子步到 92（94 层），lu n=128 从 60 到 30，gemm n=128 从 32 到 16。等待改成 WAITM：只等本子步保留的接收和自己的发送；排空的接收不等，它占用的队列下次被重绑之前由那一子步的 `pre_mask` 补等（host 算好写进描述表）。只带自家块的列消息和行消息同一子步发（锚点转发的仍在行之后）。

验证链（上机前）：`blockprog.py`（参数化调度 == 展开调度，20 组）→ `compiler/parametric.py`（角色程序的 numpy 执行 == 展开调度的 numpy 执行，20 组，差 0）→ `compiler/check_role.py`（**发射出的程序本身**：`pe.csl` 和 `pe_role.py` 由同一棵 AST 打印，Python 版带异步 fabric 驱动在所有 PE 上执行——post_recv / send / wait 事件和 CSL 的状态机一一对应——对 expected_store 差 0，11 个包全过）。
`model.json`：`predicted_cycles` 是 cost_dag calibration_v2 对等价展开调度的预测；`substeps_max_pe`、`drains_max_pe` 是角色协议特有的开销计数，上机后拟合 SEG_role。
hw 方言：fabric DSD 不带 `.fabric_color`（色来自队列绑定），和 batch 1 的 hw 包一致；sim 方言带。
没验证的只剩 CSL 编译器接不接受这些写法（`while (true)`、i16 上的 `%`/`/`、运行时 `encode_input_queue`、`post_recv/post_send` 里用 switch 选编译期微线程号）——前三样官方代码或 batch 1 的包里都用过，第四样是新的。

## 其它修正（2026-11-26）

- 展开载体的 ADD（op 4，landed 归约的加法）之前发射成 `{ const d = mem(..); @faddh(d, d, mem(..)); }`。batch 1 v2 里结果错的 14 个 GEMV 包全部是 landed（含 ADD）的，用 RECVADD 的流式包全对；早先 hw 后端的记录（2026-11-17 的编译报告 F7/F9）也说 const 绑定的派生 DSD 在 hw 后端会出问题。改成 `var d = mem(..); var s = mem(..); @faddh(d, d, s);`。这是按排除法定的根因，上机由 `gemv_bine_8x8_64_f16` 之外的 landed 包验证（本批没有 landed GEMV 包；下批加）。

## 2.5D 分层 + 归约树（`layering.py`，2026-11-26）

通用调度器之前只有 owner-computes：块的每次更新都在它的 home 上做，求和被串行化，树根本不会出现。现在把 2.5D 和树做成**方程的重写 + 新块的放置规则**，调度器本身不变：

- 重写：块 A_ij 的第 t 次原地更新（gemm/syrk/gemm_sub…）改写到分块 `P<l>_ij`，l = t % c（"mod"，层在时间上交错，右看分解用）或 t // ⌈T/c⌉（"div"，经典 2.5D GEMM）；在 A_ij 下一次被非更新操作读之前（或程序末尾），按 reduce_tree 的树（chain / binary / kary3 / bine / twolevel2——和 GEMV 的树是同一组家族）用原地 `add` 把分块折回 A_ij。更新自带符号，所以折叠全是 add，载体照旧做成 ADD / RECVADD / ADDFWD（`stream_fuse` 自动融合：n=64 的包里 46 个 RECVADD、10 个 ADDFWD）。
- 放置：`P<l>_ij` 在 home(A_ij) 沿网格环面平移 l·(dh, dw)，(dh, dw) 是搜索参数。
- 搜索：`python layering.py --alg chol --grid 8x8 --n 64 --b 8`，枚举 c ∈ {1,2,4} × mod/div × 4 种树 × 4 种平移，每个候选用 cost_dag calibration_v2 定价，并在 numpy 里对未分层调度的结果做正确性检查。

结果（`experiments/layering_chol_8x8_{64,128}.json`）：n=64 共 65 个候选，最优 c=4 mod 平移 (0,2) 二叉树 30,533 vs 2D 34,905（−12.5%）；n=128 最优同形 92,931 vs 108,722（−14.5%），lean 常数下 99,241 vs 112,847 同向；但 n=64 在 lean 常数下方向相反（36,858 vs 36,473），所以 n=64 这一项模型说不清，交给硅片。两个包进了 batch 2（第 13 项）。

缺陷记录与修正（2026-11-26 下午）：(a) n=128 的 2.5D 在 segments 下沉里用到 22 个色，超 21 上限——`gen_lean.build` 现在自动退回 relay 并把原因写进 `lowering.json`（`requested_mode` / `fallback`）；真正的修法（segments 下按色预算把一步拆成子相位）还没做。(b) multicast 下沉算错的根因找到了，不在多播本身：`emit_interp.program_df` 的预取（lookahead）用一个 **set** 记录"已提前发出的传输"，键是 (kind, 队列, 偏移)；同一子步里两个排空接收落在同一个 scratch 偏移、同一个队列上，第二个被当成重复丢掉——接收少一个，后面全错。改成计数器后 4×4 n=64 c=2 和 8×8 n=128 c=4 的 multicast 包都正确（6.1e-5 / 1.7e-4）。这个 bug 只在"同一子步同一队列有多个排空"时触发，batch 1 的 multicast 包没有这种情况所以硅片上是对的。顺带给 `validate_multicast` 加了两条检查：同一子步同一个色不能有两个源到达同一个 PE（顺序未定义），到达顺序必须等于接收发出的顺序。(c) 角色程序现在能表达分层了（见下一节）。(d) `layering.py --blocks 8,16` 把块大小也作为搜索维度：chol 8×8 n=128 下 b=8 的最优 106,082 vs b=16 的最优 144,241（calibration_v2；b=16 时 nb=8，上三角的 PE 全闲）。

## 2.5D 进参数化（`role_chol25d_*`，2026-11-26 下午）

分层写成符号程序时不需要索引里的模运算：k 循环改写成 `k = c·kk + l`，层 l 成了循环变量；层 l 的分块写成 `("P", i, c·j + l)`——列索引带着层，`Placement.layers` 解码并按 l·(dh, dw) 平移 home。折叠（树）作为 add 语句放在 A(i,k) 第一次被非更新读之前，对每一列都折全部 c 层（没被更新的分块是零，程序才均匀）。层级方程现在允许两个变量 (kk, l) 的混合进制解：t = (lev − c₀)/a，kk = t // c，l = t % c。折叠 add 的 ASAP 层级随层周期变化、不是仿射的，`fit_levels` 对这类语句用程序的周期斜率加一个"≥ ASAP 处处成立"的截距——早期实例比 ASAP 晚一点，但所有生产者用同一组公式，依赖仍满足（`DFSchedule.verify` + numpy 对 LAPACK 验证，c=4 8×8 nb=16 误差 1.3e-6）。

| 包 | pe.csl | desc words/PE | store | 层 / 子步 / 排空 | 模型 | 对照 |
|---|---|---|---|---|---|---|
| `role_chol25d_c4_s02_8x8_64` | 678 | 437 | 832 | 见 model.json | calib2 对等价展开调度 | 展开版 `chol_25d_c4_mod_s02_binary_8x8_64_tiles`、2D 角色版 `role_chol_8x8_64` |
| `role_chol25d_c4_s02_8x8_128` | 678 | 1,013 | 2,432 | 见 model.json | 同上 | 展开版 `..._128_tiles_relay`、`role_chol_8x8_128` |

两点差别要知道：角色版折全部 c 层（展开版 `layer_reduce` 跳过没更新的层），前 c−1 列多几次零块的 add 和传输；角色版的层级是周期公式（比 ASAP 多出的步数见 model.json 的 `levels`）。
