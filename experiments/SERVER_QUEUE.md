# 服务器运行队列

在服务器上拉取仓库后，按顺序运行下面"待跑"的批次。跑完把结果 CSV 提交回仓库（路径见每项），并在本文件里把该项移到"已完成"。
所有命令都从仓库根目录执行。除非另注，用 cs_sdk-2.10（与 appliance 同一编译器）；集群恢复后同一批包直接上 CS-3。

## 待跑

### batch13：前 4 名候选（统一成本模型），实测选最优（2026-12-03 加入，在 batch12 之后跑）
说明：`experiments/batch13/README.md`。68 个包（17 个配置 × 4 个候选），列表 `packages_hw.txt`；服务器先生成 chol/lu n=256 与 spmv 16×16、两个 SuiteSparse。跑完用 `pick_best.py` 选最优。

### batch12：batch10 / 11 运行期间新增的实验（2026-12-03 加入，在 batch11 之后跑）
说明：`experiments/batch12/README.md`。CS-3 12 个（GEMV 全程同步载体与树 A/B、稠密接收方式 A/B），模拟器 3 个（app 的 T 翻倍包，另加跑 `experiments/sim6/` 的三个旧包作对照）。不需要先生成。

### batch11：最终结果表的多配置实验（2026-12-03 加入，**替代 batch10，最高优先级**）
说明、搜索结果与基线配置表：`experiments/batch11/README.md`。31 个包已生成并通过 lint + 执行器检查（CS-3：`packages_hw.txt` 22 个；模拟器：`packages_sim.txt` 9 个），成本模型已重拟合。
先在服务器生成：`python3 experiments/batch11/regen.py chol_8x8_256 lu_8x8_256`；下载 west0497 / dwt_512 到 `experiments/matrices/` 后再生成两个 SuiteSparse SpMV。
role 包设 10 分钟运行超时。结果目录：`experiments/batch11/results_cs3_<UTC 时间戳>/`（模拟器：`results_sim_<时间戳>/`）。

### batch10：主表全部 kernel 用完整工作流重新生成（2026-12-03 加入，**最高优先级**）
说明与审计表：`experiments/batch10/README.md`。18 个包已生成并通过 lint + 执行器检查（列表：`experiments/batch10/packages_hw.txt`）。
先在服务器生成三个大包（每个超过 3 分钟）：
```
python3 experiments/batch10/regen.py trsm_8x8_128 gemm_8x8_128 chol_8x8_256
```
CS-3 优先级：chol_8x8_64 → chol_8x8_128 → lu_8x8_128（unrolled 与 role）→ gemm_8x8_64（2.5D，和旧的 2D 包对照一次）→ gemv → spmv ×2 → spmm/sddmm/spgemm → stencil_col → 三个服务器生成的包。
heat/grayscott/swe 的 `_sim` 包在 SDK 模拟器上运行；hw 版在 CS-3 上运行。每个包重复 3 次，报告中位数。
结果目录：`experiments/batch10/results_cs3_<UTC 时间戳>/`。

### batch8 第二轮（2026-12-03 加入）
第一轮的 5 个 outer 包因为 `tile_tmp` 声明被裁剪而编译失败，已修复并重新生成（见 `experiments/batch8/README.md`、README_experiments §49）。所有包重新生成过，文本可复现（源码哈希会变；row 包只差独立指令的顺序）。
```
git pull
python experiments/batch8/regen.py role_chol_8x8_256      # 约 5 分钟；生成 role_chol_8x8_256 与 _row，更新 packages_hw.txt
```
按优先级在 CS-3 上运行（用第一轮的真机流程：编译 → 运行 → 数值检查，PE cycles 取最大值）：
1. `tile1_gemm_1x1_n8`（outer）——先单独跑，确认外积形式能编译、数值正确，并给出外积瓦片的真机速度；
2. 其余 4 个 outer：`tile1_chol_1x1_n16_b8`、`gemm_generic_cyclic_8x8_64_tiles`、`chol_generic_cyclic_8x8_64_tiles_taskproto`、`chol_generic_cyclic_8x8_128_tiles_taskproto`；
3. `role_chol_8x8_256` 与 `role_chol_8x8_256_row`；
4. 每个完整配对（outer + row，含 LU）再重复 2 次，共 3 次，报告中位数与波动。

结果目录：`experiments/batch8/results_cs3_<UTC 时间戳>/`（results_hw.csv、manifest.json、编译失败包的 compile.log）。

### batch9：Cholesky 的 b=4 块（2026-12-03 加入）
说明：`experiments/batch9/README.md`。6 个包（3 对）都在 `experiments/batch9/hw/`，不需要先生成。
在 CS-3 上按 batch8 同样的流程运行，优先级：`chol_generic_cyclic_8x8_64_b4_tiles_taskproto` 这一对 → `role_chol_8x8_128_b8` 这一对 → `role_chol_8x8_128_b4` 这一对。每对重复 3 次。
结果目录：`experiments/batch9/results_cs3_<UTC 时间戳>/`。

### batch14：Gray-Scott / SWE 去掉字段打包（2026-12-03 加入）
说明：`experiments/batch14/README.md`。batch10/11 中 GS/SWE 在 SDK 2.10 上报 SS>16 编译失败，本批去掉字段打包。
16 个包都在 `experiments/batch14/hw/`，不需要先生成。真机版在 CS-3 上跑，`_sim` 版在 SDK 模拟器上跑；每个包 3 次，报告中位数。
优先级：`grayscott_2x2_t4_T10_nobundle`、`swe_8x8_t1_T50_nobundle`（Table 4 主行）→ 两个 T 加倍 → 4 个扩展配置。
结果目录：`experiments/batch14/results_<cs3|sim>_<UTC 时间戳>/`。

### batch13 补充（2026-12-03）
SuiteSparse 的 west0497、dwt_512 已放进 `experiments/matrices/`，两个配置的 top-4（8 个包）已在本地生成并加入 `batch13/packages_hw.txt`，服务器不必再生成。HLRS cerebras-spmv 基线请用同一份 `.mtx`（dwt_512 是 pattern 矩阵，数值取 1）。
代价模型按 30 个点重新拟合（LINK_W=1.5，O_DSD_2D=124，RATE_2D=3.96）。`chol_8x8_64`、`lu_8x8_64`、`gemv_16x16_256_f16` 三个配置已按新常数重新生成 top-4（chol 的第 3、4 名变了）；其余 14 个配置的排序在新旧常数下待服务器生成时重排，`git pull` 后再生成即可。
GEMV f16 包的数值检查请对照逐步 f16 模拟参考（用户已验证三个配置与模拟器、历史真机完全一致），不要用 1e-4 的 f32 门槛；请补报这三个配置的周期。

### batch15：提取器 vs 枚举最优，SuiteSparse（2026-12-03 加入）
说明：`experiments/batch15/README.md`。6 个包（west0497、dwt_512、gre_512 各一对 extracted/enumerated）在 `experiments/batch15/hw/`，不需要先生成。
CS-3，按 batch8 流程，每个包 3 次报告中位数；数值检查用相对误差（west0497 元素达 6.9e5）。替换论文 7.3 的三个草稿数。
结果目录：`experiments/batch15/results_cs3_<UTC 时间戳>/`。

### batch16：f16 SpMM 卡死二分（2026-12-04 加入）
说明：`experiments/batch16/README.md`。5 个包在 `experiments/batch16/hw/`，每个只改一个变量（dtype / xp / N / design 路径）。
**先在 SDK 2.10 模拟器上跑**并导出卡住包的 PE 状态；再上 CS-3，超时 300 秒。f16 包数值检查不要用 1e-4 绝对门槛。

### batch17：补齐 8×8 的全部缺失实验（2026-12-04 加入）
说明：`experiments/batch17/README.md`。三部分：
- **A 基线（CS-3）**：Sandoval LU n=64/128/256；MeshGEMV 8×8 n=64/256、16×16 n=256（两个计时窗口）；HLRS rmat/west0497/dwt_512（8×8）、plaw12_256（4×4）、plaw12_1024（16×16）；CereSpMM d05/plaw12 × N=8/32；EPCC wse-stencil smoke-test（6 邻居 Jacobi）Z=32/64/128。（SDDMM 已取消，12-04：不再作为对比项，请停止其作业。）矩阵在 `batch17/matrices/`。
- **B 我们的包**：`python3 experiments/batch17/regen.py`（chol/lu 256、SpMV 16×16 的 top-4），CS-3 每个候选 3 次。GEMV 的逐步 f16 校验也请做。
- **C 应用（模拟器）**：`batch17/apps/` 的 heat 8 个包上 SDK 2.10 模拟器；Tungsten 九个配置（test.rc 行在 README 里）上 Labs simfabric，报"所有计算 PE 首末指令"的周期和应用自报的周期。
优先级：A2、A3、A5（数据最快、替换草稿值）→ A1 → C → B → A4。

### batch18：应用每步开销拆分 + 新 lowering（2026-12-04 加入）
说明：`experiments/batch18/README.md`。64 个包在 `experiments/batch18/hw/`，SDK 2.10 模拟器，每包 1 次。
variant new = 今天的 lowering（buffered blocking send + 合并空等待的段）；base = batch17；nocomp / nocomm 只看周期，数值失败是预期的。
若有包卡死，请报告包名（说明 16 字缓冲假设不成立）。优先级高于 batch17 剩余项：结果直接决定应用部分的改进方向。

### batch19：f16 SpMM top-4（修复后的生成器，2026-12-04 加入）
说明：`experiments/batch19/README.md`。20 个包（d05/plaw12 × N=8/32，各 top-4）在 `experiments/batch19/hw/`。CS-3，每候选 3 次冷会话；数值用逐步 f16 舍入参考。
服务器的对齐修复已合并进代码（`compiler/emit_interp.py`、`compiler/gen_lean.py`、`tests/test_sparse_fp16_alignment.py`），与本地 12-04 的改动并存；batch13 的 SpMM 包作废。

### batch21：当前 lowering 下的 9 个应用配置 + 标量展开 + 瓦片放大（2026-12-05 加入）
说明：`experiments/batch21/README.md`。30 个包在 `experiments/batch21/sim/`（`packages_sim.txt`），SDK 2.10 模拟器，每包 1 次；heat t32 的 2 个包请按 README 在服务器生成。
先把主工作树更新到最新提交（包含 `tilegen.UNROLL_SCALAR`），只跑仓库里的包，不要用旧工作树重新生成。
Tungsten：README 里新增 6 行（heat t16/t32、Gray-Scott 4×4 t16），并给已有配置各补一次 2T。优先级最高：结果直接替换 Table 4 的应用行。
batch18 已完成（2026-12-05，32/32）。

### batch22：应用改用 100×100 PE（2026-12-05 加入）
说明：`experiments/batch22/README.md`。14 个包请在服务器生成（`python3 experiments/batch22/regen.py`，本地 numpy 检查超时），SDK 2.10 模拟器，每包 1 次。
**先跑探测** `heateq9pt_100x100_t2_T30/T60`，报告稳态每步后再跑其余 12 个。Tungsten 100×100 补 5 个 2T（README 列出）。
生成前先把主工作树更新到最新提交。batch21 已完成（2026-12-05，30 PASS，Gray-Scott 4×4 t16 卡住待查）。

### batch22 更新（2026-12-06）：Part A 放行 Gray-Scott 和 SWE
探测每步 905.9，增长来自 heat 的周期边界。Gray-Scott 和 SWE 没有回绕边，现在生成并在 SDK 2.10 模拟器上跑（8 个包）：
`python3 experiments/batch22/regen.py grayscott swe`。heat 的三个配置移到 batch24。Tungsten 100×100 的 5 个 2T 照常补跑。

### batch24：heat 周期边界改用折叠放置，100×100（2026-12-06 加入）
说明：`experiments/batch24/README.md`。生成器的设计改动 `stencil_eq.PLACE`（周期轴折叠放置），模型下 heat t2 每步在 8×8 到 64×64 上都是 640。
- S：heat t2/t4/t8 100×100 模拟器包，T30/T60（6 个，服务器生成：`python3 experiments/batch24/regen.py heateq9pt_100x100`），取代 batch22 的 heat 行。
- H：heat t2 100×100 CS-3 包，T30/T60（2 个，同上命令一起生成），与 batch22 探测同平台对照。
- C：heat t2 4×6 CS-3 包，恒等放置，T30/T60（2 个，已在 `batch24/hw/`），同平台小网格点。
优先级：S 的 t2 → H → S 的 t4/t8 → C。

### batch23：瓦片核生成器的两项设计改动（2026-12-05 加入，优先于 batch22）
说明：`experiments/batch23/README.md`。32 个包在 `experiments/batch23/sim/`，heat t32 的 4 个请在服务器生成。SDK 2.10 模拟器，每包 1 次。
新指令形式 `@fmaxs`/`@fnegs`：若编译失败请贴错误行。batch22 的 100×100 包请在 batch23 之后用最新生成器生成（同一提交即可）。

## 已完成
- batch8 第一轮（2026-12-03，`results_cs3_20261203T055850Z`，CS-3）：row 6/6 通过；outer 仅 role LU 通过（196,978 对 240,628，1.222×），其余 5 个 `tile_tmp` 未声明，已修复，见第二轮。
