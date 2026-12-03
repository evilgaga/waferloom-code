# agent/ — self-evolving coding agent 外层（2026-11-25）

编译器之外的一层：LLM 只写**编译器的输入**（块方程 + tile kernel IR + 参考答案），编译器是唯一的裁判。
经验库里只存被 harness 验证过的"失败→修正"和"写法→代价差"。

```
用户文字 ──► loop.py ──(system + api + 检索到的经验)──► LLM 写 plugin.py
                 │                                              │
                 │◄──── repair 提示（stage/code/错误原文）◄──── harness.py（10 个阶段，第一个失败处停下）
                 │                                              │ ok
                 ├──► variant 提示：同一算法的另一种等价写法 ──► harness ──► 比较搜出的最优设计代价（seed sensitivity）
                 └──► reflect 提示：从轨迹里抽取可复用经验 ──► experience/library.jsonl（candidate → confirmed）
```

## 文件

| 文件 | 作用 |
|---|---|
| `harness.py` | 裁判。`python agent/harness.py <plugin.py> --grid 8x8 --n 64 --b 8 --out DIR`。阶段：load → vectorise → kernel_tests → dag → reference → schedule → numpy → cost → package → execute。输出 `DIR/report.json`（`ok/stage/code/error/designs/best`）和每个 placement 的完整 CSL 包（`DIR/cyclic/`、`DIR/blocked/`，`bash build.sh` 可直接上 CS-3）。 |
| `kernels/_template.py` | agent 要写的文件的模板：`build_dag(nb,b)`、`KERNELS`、`reference(n,b)`，可选 `KERNEL_TESTS`。 |
| `kernels/chol.py` | 按 agent 应有的形式手写的 Cholesky，harness 验证通过（8×8 n=64：29 步、56 次多播、numpy 误差 2.9e-6、模型 34,905 周期 calibration_v2）。提示词里的 worked example。 |
| `prompts/system.md` | 角色与边界：只写输入，不写 PE/路由/CSL；harness 说了算。 |
| `prompts/api.md` | 从 `blockdag.py` / `tilegen.py` 代码里抄出来的精确 API 与向量化规则（哪些语句形状能变成一条 DSD builtin）。 |
| `prompts/task.md` `repair.md` `variant.md` `reflect.md` | 四个模板。 |
| `experience/library.jsonl` | 经验库，每行一条；种子 6 条都绑定了我们已有的实验证据。 |
| `eval/tasks.jsonl` | 10 个任务的文字描述：5 个 train（chol, trsm_left, gemm, lu, syrk），5 个 heldout（trsm_right_upper, trmm, gemm_nt, spd_solve, 两侧三角变换）。 |
| `loop.py` | 单任务循环。 |
| `eval.py` | 消融：A 冷启动（无经验、无反思）vs B 经验累积（train 顺序跑，再 heldout 迁移）。 |

## 在服务器上运行

```bash
cd wafer_compiler
# 1. 裁判自检（不需要 LLM）
python agent/harness.py agent/kernels/chol.py --grid 8x8 --n 64 --b 8 --out /tmp/h_chol
# 2. 单任务，API 后端
export ANTHROPIC_API_KEY=...        # 或 WL_AGENT_MODEL=claude-sonnet-4-5
python agent/loop.py --task lu --backend api --model claude-sonnet-4-5 --grid 8x8 --n 64 --b 8
#    或 Claude Code CLI 后端（登录节点上已有 claude 的话）
python agent/loop.py --task lu --backend claude-cli --model sonnet
# 3. 完整消融
python agent/eval.py --backend api --model claude-sonnet-4-5 --grid 8x8 --n 64 --b 8 --repeats 1
```
每次运行落在 `agent/runs/<task>/<时间戳>/`：`iter_k.py`（每次尝试的 plugin）、`iter_k.prompt.md`/`.response.md`（发出去和收回来的原文）、`h_k/report.json`、`summary.json`。不需要 LLM 时用 `--backend mock --mock-dir DIR`（按文件名顺序回放 `*.py` / `*.json`），用来测循环本身。

依赖：`numpy`；API 后端需要 `pip install anthropic`；`claude-cli` 后端需要 `claude` 在 PATH（用 `claude -p --system-prompt ... --output-format text`，若你那边的版本参数名不同改 `loop.py: call_llm`）。

## 经验条目

```json
{"id":"e4","kind":"fix|formulation|reference|text2eq","tags":[...],"trigger":"kernel_wrong on a right-sided triangular solve",
 "lesson":"...","before":"...","after":"...","evidence":{"task":"seed","run":"...","note":"..."},
 "status":"candidate|confirmed|retired","source_task":"chol","uses":1,"helped":1}
```
检索：tag 重合 + trigger 与 harness 的 stage/code 匹配，取前 6 条塞进提示；写初稿时偏向 formulation/text2eq/reference，修复时偏向 fix。
记账：一条经验被放进 repair 提示、且下一次尝试通过了之前失败的阶段 → `helped += 1`；在**另一个**任务上 helped 过的 candidate 升为 confirmed。reflect 只能产生 candidate。导致失败的条目可以手工改 `status: retired`，不会再被检索。

## 要量化的指标（eval.py 输出）

- 成功率、到首次通过的迭代次数：A 冷启动 vs B 有经验，分 train / heldout 看。**只有 heldout 上迭代次数下降才算"演化"有内容**；只在 train 上变好是缓存。
- `best_cost`：harness 在 cyclic/blocked 两种放置下用 cost_dag（calibration_v2 常数）算的最优设计代价。
- `seed_sensitivity`：同一任务被接受的多种写法（初稿 + variant）搜出的最优代价之差。这个数衡量"写法"这一隐式搜索维度有多大；随着把 agent 发现的写法差异固化为 egglog 重写规则，它应当下降。
- 库的增长与 confirmed 比例。

## 边界与已知限制

- harness 的映射搜索只有 cyclic/blocked 两种放置 + 现有的 generic 调度器；2.5D 分层、归约树家族还没进 generic 调度器，所以 variant 轮能体现的代价差目前主要来自步数/多播数（见 e5 的证据）。
- 模型排序和硅片会反（batch 1 v2：streamed 模型选的树预测 296、硅片 402，bine_line 硅片 392）。经验里 formulation 类的"更便宜"都应在 CS-3 上复核一次再升 confirmed：`DIR/<place>/` 就是可直接 `bash build.sh` 的包。
- `--n` 与 `--grid` 固定；plugin 要求对一般 nb、b 可用，harness 可换尺寸复跑。
- 块名不能含下划线（store map 用 `name_i_j`）。
