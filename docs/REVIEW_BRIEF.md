# WaferLoom 审查简报（2026-11-28）

给独立审查者的入口：设计目标、当前设计落在哪些文件、怎么验证。工作副本在 `C:\Users\nalon\source\wafer_compiler`（下面的路径都相对它）。

## 1. 设计目标

WaferLoom 把一个**静态块数据流**（块、块的归属、块之间的消息都在运行前确定的线性代数或模板计算）编译成 Cerebras CS-3 的 CSL 程序。目标按优先级：

1. **输入只写"算什么"**：索引语句（`C[i,k] += A[i,j]B[j,k]`，稀疏操作数标注格式）、块递推（Cholesky/LU/TRSM）、模板方程（heateq/gray-scott/swe）。放置、通信、颜色、队列、任务协议、瓦片内核、CSL 都由系统给出。
2. **搜索空间是恒等式的闭包，不是设计清单**：块范围上的五条恒等式（I1 列切、I2 行切、I3 加法交换、I4 置换、I5 转置）生成切点、归约树、流水线、坐标等所有设计；已发表的三个 CS 稀疏核设计（官方 SpMV train、HLRS 1-D 行、CereSpMM SA-BB、Shah H-stationary）都要是闭包成员。用 e-graph（egglog）证成员关系，用 DP 从闭包提取候选，再用校准过的成本模型重排。
3. **通信由坐标推出**：owner computes，操作数不在本 PE 就沿行/列播送，归约的分片不在同一 PE 就成为加法树。
4. **成本模型的每个常数都来自 CS-3 实测包**，硅片数回流到常数；两套常数（lean、calib2）的分歧由硅片裁决。
5. **程序体积与问题规模无关**：role 载体（描述子驱动的状态机）替代展开载体；n=256 的 Cholesky 要赢官方手写（已做到：813,996 vs 981,359，1.206×）。
6. **每条箭头都验证**：numpy 执行器 → 指令级执行器 → DMA 时序镜像（竞争检测）→ CSL lint → CS-3 期望存储。
7. **LLM 生成的部件是可提交物**：瓦片内核由 `kernelgen.Spec(语句, 格式)` 生成（CSL + numpy 语义 + 成本，同一循环结构）；新存储格式是四方法插件，由同一执行器检验（`agent/`）。

## 2. 当前设计的位置

| 层 | 文件 | 说明 |
|---|---|---|
| 入口 | `wc.py` | 所有子命令：`gen chol/dag/role/spmv/stencil/auto`，`search spmv`，`check`，`ir spmv` |
| 前端：索引语句 | `tensor_stmt.py` | `Stmt` 解析、`build()` 把语句+切点+坐标+归约变成块 DAG；`spmv_from_stmt/gemm_from_stmt/sddmm_demo/spgemm_demo`；`gen` 子命令 |
| 前端：块递推 | `blockprog.py`, `blockdag.py`, `dataflow.py` | Cholesky/LU/TRSM/GEMM 的块 DAG 与 PE 视图；`BD.schedule` 放置与分步 |
| 前端：模板方程 | `stencil_eq.py` | 字段、半径、边界、相位 → DAG；三个 Tungsten 应用 |
| 搜索：恒等式闭包 | `spmv_egraph.py`（egglog 规则 I1–I5，成员检查）、`identities_egraph.py`、`reduce_egraph.py`、`gemm_egraph.py` | `python spmv_egraph.py 2x4` 复现 §3 的成员检查 |
| 搜索：提取 | `spmv_extract.py` | 候选切点、(列范围, PE 矩形) 上的 DP、top-K、calib2 重排；`compare()` 对枚举 |
| 搜索：枚举轴 | `sparse.py` | `spmv_search(树, 格式, xp, reorder, split)`，`partition/reorder`，格式 csr/coo/ell/dia + 插件，**瓦片常数（2026-11-28 按 CS-3 校准）** |
| 搜索：层/2.5D | `layering.py` | 2.5D 层化 + 归约树作为 DAG 变换；`RANK="lean"`（硅片裁决后） |
| 成本模型 | `compiler/cost_dag.py` | DAG 仿真：瓦片周期 + 词/跳/等待/争用；lean 与 calib2 两套常数；融合加法按加法所在步计价（11-28 修） |
| 映射与下沉 | `compiler/expand_df.py` | relay / multicast / segments / **ring**（11-27）四种降低；队列预算拆子步 |
| 颜色与环 | `fabric.py`, `ring_colors.py` | 路由、switch 位置、`RingFabric`（颜色按轴专属、4 位置环）；设计文档 `docs/color_ring_design.md` |
| 载体：展开 | `compiler/gen_lean.py`, `compiler/emit_df_unrolled.py`, `compiler/emit_interp.py` | 直线程序；emit_interp 也是 switched/ring 包的发射路径 |
| 载体：role | `compiler/parametric.py`, `compiler/emit_role.py` | 描述子驱动状态机；`STAGGER_AXES` 两轴错峰（11-28）；`--role-barrier/--role-profile` |
| 瓦片内核 | `tilegen.py`（库核 + hoisted/materialised 两种发射；11-28 DSD 池化）、`kernelgen.py`（语句→内核生成器、格式插件接口） | |
| LLM 提交物 | `agent/prompts/format_api.md`, `agent/formats/*.py`, `agent/format_harness.py` | 格式插件契约、模板、SELL-C 示例、检验流水线 |
| 验证 | `compiler/check_package.py`（指令级执行器 + lint，ring 语义）、`compiler/check_role.py`（role 镜像 + DMA 竞争检测）、`compiler/csl_lint.py`、`compiler/interp_numpy.py` | |
| 回归 | `tests/regress.py --quick` | 17 个阶段，当前全过 |
| 包 | `experiments/batch2/hw/*`，清单 `experiments/batch2/packages_hw.txt`，运行顺序与预期 `experiments/batch2/RUN_ORDER.md` | 每个包：layout.csl、pe*.csl、stores、run.py、model.json |
| 实验台账 | `experiments/README_experiments.md` §1–§30 | 每一节一个决策或一批包；§28–§30 是对 batch2b 报告的回应 |
| 设计文档 | `docs/sparse_unified_design.md`（稀疏内核统一与两种前端）、`docs/color_ring_design.md`、`baselines/SPARSE_GAP.md`（对已发表设计的覆盖） | |
| 论文 | `paper/sec3_overview.tex`（§3 + 贯穿示例）、`paper/fig/fig1_pipeline.svg|pdf`、`paper/fig/fig2_example.svg|pdf`、`paper/example_numbers.py`（§3 全部数字可复现）、`paper/sec_design_principles_notes.tex`、`paper/README.md` | 生成图的脚本 `paper/make_fig1.py`、`make_fig2.py` |
| 基线 | `baselines/`（社区代码归档、`SOURCES.txt`、`results/`） | `baselines/tungsten_labs/` 为 All rights reserved，不再分发 |

## 3. 审查者可以直接跑的检查

```
python tests/regress.py --quick            # 17 阶段
python spmv_egraph.py 2x4                  # 恒等式闭包成员检查
python spmv_extract.py --grid 8x8 --n 512 --pattern plaw:12   # 提取 vs 枚举
python paper/example_numbers.py            # 论文 §3 的每个数
python experiments/fit_sparse.py           # 稀疏常数对 CS-3 的残差
python ring_colors.py                      # 颜色环分配的数量表
python compiler/check_role.py experiments/batch2/hw/role_gemm_8x8_64_stagger   # role 镜像 + 竞争检测
python wc.py check experiments/batch2/hw/<包>                                   # 指令级执行器 + lint
```

## 4. 已知未闭合的问题（审查时请重点看）

1. gemm 的 role 载体在 CS-3 上数值撕裂：硅片判决为接收落地层 +4 词错位，只在行、列两轴同时接收时出现；我们的镜像在掩码之上建模，抓不到。缓解 `--stagger-axes` 的三个包待硅片。
2. 稀疏成本模型对 xp>1 仍低估 1.3×；校准点只有 10 个包。
3. 提取器在带状矩阵上输给枚举（DP 代理对 dia 瓦片定价偏差）。
4. role 载体常数开销 +15%（prof 包待硅片）；role-2.5D 两包编译失败原因未定（等 cslc 日志）。
5. ring 降低的 ADV/drain 常数未进成本模型；mirror_band 包可能链接 OOM。
6. 论文 §3 篇幅 2.1 页，预算 1.25 页，最后再压。
