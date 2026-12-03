# 颜色时分复用：环形 switch 设计（2026-11-27）

待办第 9 项。问题：pass-through 的 segments 降低给每个（源，轴）一种静态颜色，n=128 cyclic 要 17 色，
mirror_band 要 >21 色，于是回退到 relay（存储转发），§15 的对称折叠因此没有穿透版的硅片数。
目标：用硬件的 switch 位置把颜色在时间上复用，让颜色数与源的数量无关。

## 1. 硬件事实（全部来自已有的探针/运行，不是文档猜测）

| 事实 | 来源 |
|---|---|
| WSE-3 每色每 PE 一条路由，`rx` 只能一个方向（max_rx = 1） | `fabric.ARCH_RULES["wse3-hw"]`，SDK 1.4 运行学到 |
| 每色 4 个 switch 位置，**成环**：pos3 之后的 ADV 回到 pos0；128/128 次 ADV 正确推进，每次 ~0.5 周期 | 2026-11-06 硬件探针 |
| SWITCH_ADV 是源在该色上发完数据后**带内**发出的控制 wavelet，沿当前路由传播，经过的每个路由器推进一格（含源自己）；`pop_on_advance` 弹出它 | csl-examples cholesky 的协议，`fabric.SwitchColor` 已按此实现并在 `out_trsm_8x8_switched` 上硅片验证过 |
| 可路由颜色 21（0..20）；每 PE 6 个可用输入队列（0/1 归 memcpy） | v7 硬件运行、SpaDA 常数 |

现有的 `SwitchFabric` 用了位置但**明确不用环**（"No ring wrap-around is used"）：每 (色, PE) 最多 4 个位置用完即止，所以 chol cyclic 的 switched 降低在第 37 步就用光 21 色。环是这次设计的全部增量。

## 2. 方案

**流的形状：整线泛洪。** 每条消息是一个"整线泛洪流"：源 `rx RAMP → tx {E, W}`，源西侧 PE `rx E → tx {W, RAMP}`，东侧 `rx W → tx {E, RAMP}`，两端只 `tx {RAMP}`（列向同理）。这是 `expand_dataflow_multicast` 已有的流形，与 segments 的区别是**线上每个 PE 都在流上**（不需要的 PE 把它 drain 进 scratch）。

**为什么要整线。** 流关闭时的 ADV 沿当前路由走，整线泛洪让线上**每个 PE 的推进次数相同**——这是环能用的前提：第 k 次推进后 PE 处于 `ring[k mod 4]`。而一个 PE 在整线泛洪上的路由只取决于源在它的哪一侧（西/东/自己/端点），所以 (色, 线) 上任何 **4-周期的源序列** 都能装进一个环：`ring[j] = 第 j 个源`，j = 0..3，之后循环。

**颜色是按 PE 的路由。** 行 r 和行 r' 的 PE 不相交，同一个颜色 id 可以同时服务所有行（各自的环在各自的 PE 上）。所以颜色数 = 单条线上需要的环数的最大值，与行数无关。**但一个 PE 只有一个物理环**，而它同时在一行和一列上——颜色必须专属一个轴（行色 / 列色），否则两条源序列会混进同一个环。

**分配器**（`ring_colors.py`，可执行）：按 DF 步为阶段，每个阶段的流 (轴, 线, 源) 首次适配到同轴的颜色 c，条件是该 (c, 线) 的环在当前计数 k 处要么是空位（环未满）要么已经等于这个源；同一阶段同一线上两条流不能同色（busy）。每条流关闭时**总是**发 ADV（不做 elision——elision 会让推进次数因 PE 而异，破坏环的周期性）。

**顺序规则。** 新源必须在上一条流的 ADV 经过它之后才发。整线泛洪保证它在线上、收到了数据和 ADV；但它的路由器只有在把数据交给 RAMP 队列之后才能让 ADV 通过——如果它是不需要数据的 PE 且 drain 没被消费（队列满），路由器背压，ADV 过不去，新源在旧位置上注入 RAMP 的 wavelet 没有匹配的 rx。所以规则是：**一个 PE 在某色上做源之前，必须已经 wait 过它在该色上的上一次接收，即使那是 drain**（相当于 role 载体 pre_mask 的按色版本，不能像 segments 那样把 drain 推迟到换绑时）。

**队列。** 每 PE 同时绑定的颜色 = 它所在行、列在该阶段用到的颜色数，必须 ≤ 6；超过就把阶段拆成子阶段（现有 `auto_split` 的概念）。当整个程序的颜色数 ≤ 6（cyclic 家族，见下表）时，**队列可以在程序开始时一次性静态绑定，全程不换绑**——§25 讨论的换绑语义问题对这一家族整体消失。

## 3. 数量（`python ring_colors.py`，8×8，b=8；"segments" 是现在的静态颜色数）

| 程序 | 步 | 每源颜色 (h+w) | segments | **环** | 单阶段最多色/PE |
|---|---|---|---|---|---|
| chol nb=16 cyclic | 61 | 16 | 17 | **3** | 1 |
| chol nb=16 mirror_band | 69 | 16 | 失败（>21） | **11** | 7 |
| chol nb=32 cyclic | 125 | 16 | 17 | **3** | 1 |
| chol nb=32 mirror_band | 149 | 16 | 失败 | **12** | 8 |
| lu nb=16 cyclic | 76 | 16 | 18 | **6** | 1 |
| lu nb=16 mirror_band | 76 | 16 | 失败 | **12** | 8 |
| lu nb=32 cyclic | 156 | 16 | 18 | **6** | 1 |
| gemm nb=16 cyclic | 32 | 16 | 18 | **4** | 1 |
| trsm nb=16 cyclic | 62 | 16 | 18 | **5** | 1 |

读法：cyclic 家族的源序列是周期的（面板列 k mod 8），3–6 色就够，而且每 PE 每阶段只有 1 色 → 全程静态绑定。mirror 家族 11–12 色进 21 的预算（现在是回退 relay），但有的阶段一个 PE 要 7–8 色，要拆子阶段，拆法和代价（每拆一次多一个 wait）是实现时要量的。

## 4. 代价

- 每条流一次 ADV：~0.5 周期，可忽略。
- 整线泛洪的 drain：不需要数据的 PE 也收一遍（进 scratch）。cyclic chol 的行/列广播本来就是整线；mirror 的部分线广播会多收。multicast 降低已经付这个代价，它在 batch 1 上和 segments 差不多。
- 子阶段拆分：仅 mirror 家族。
- 相比 relay 回退：relay 每跳重发整块（S 开关实测 0.6–2.4%，且 mirror 的收益本来就要靠穿透才看得到）。

## 5. 实现清单（2026-11-27 晚：1–4 已做，见 experiments/README_experiments.md §27；5 未做）

1. [做了] `expand_dataflow_ring(S)`：用 `multicast_streams` 的整线流形 + `ring_colors.allocate` 的分配，每流带 `close=True`；drain 必须在该 PE 下一次做源之前被 wait（按色的 pre-wait）。
2. [做了] 验证：`validate_switched` 用的 fabsim 执行器已经改成环语义（`fabric.RING_SWITCH`，`route_table` 和 `interp_numpy.cur_table` 取 `adv mod len`），跑 chol/lu/gemm cyclic 与 mirror 各一个。
3. [做了] 发射器：位置补齐到 4（环长固定为 4，缺的位置重复最后一个路由，永远不会走到）；ADV 发射已有（op 7，SpaDA 编码）；队列绑定：颜色 ≤ 6 时静态，否则沿用动态池。
4. [做了] 包：`chol_8x8_64_ring`（3 色）与 segments 版 A/B；`chol_mirror_band_8x8_128_ring` 与现在的 relay 回退版 A/B；`role` 载体暂不改（它用每源颜色 + 换绑）。
5. [未做] 校准：ADV 的 0.5 周期和 drain 的额外接收进 cost_dag。

## 6. 和 §25 的关系

如果 barrier 判别坐实 role 载体的撕裂来自换绑或在飞微线程的会计，环方案给 cyclic 家族的"全程静态绑定"是另一条出路：颜色 ≤ 6 的程序根本不换绑。它不解决 mirror 家族（11–12 色），那里仍要动态池。
