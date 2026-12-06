# batch23：瓦片核生成器的两项设计改动（SDK 2.10 模拟器，对照 batch21 cur）

## 目的
batch21 后剩下的差距主要在瓦片核计算：Gray-Scott 每步约为 Tungsten 的 1.7 倍，heat 大瓦片每格每步 10.6 对 9.6。本批测编译器的两项设计改动，都是生成器自己的选择，没有改任何应用的写法：

| 改动 | 内容 | 开关 |
|---|---|---|
| `tilegen.VECTOR_MINMAX` | 向量与标量的 min/max 有了向量形式（`@fmaxs`；min = 取负、max、取负）；嵌套的 clamp 先按上下界拆成两条语句。之前没有向量形式，退回逐格的标量循环 | `WL_VECTOR_MINMAX=0` 关 |
| `stencil_eq.PAIR_SUMS` | 线性组合的恒等式：同一字段在列偏移 +d、−d 上系数相同的两项共用一个"对和" p = f(j−d) + f(j+d)，每个字段和偏移只算一次，供所有行偏移使用。对称 9 点模板从 9 次向量运算降到 7 次。生成器给两种形式都定价，保留便宜的（`auto`）；t2 的标量形式保留原式 | `WL_PAIR_SUMS=off` 关 |

另外修正了代价模型（不影响生成的代码）：
- `cost_dag.predict` 对重复体按全部 T 次重复定价（之前只算一次循环体，heat T=30 和 T=60 的预测相同），对所有 kernel 和应用一视同仁；
- `KERNEL_FORM=auto` 时按实际选中的形式定价（之前一律按向量定价）；
- 光晕帧上的扁平扫描按一维向量定价，用联合拟合的一维常数（之前按 mem4d 速率）。稠密 kernel 的 30 点联合拟合不变（rms 0.105）。
- 注意：本批包里的 model.json 是改动前生成的，预测值请以 `cost_dag.predict` 为准。

## 变体
- `d23`：当前默认（两项都开）
- `nopair`：d23 加 `WL_PAIR_SUMS=off`，只在 `auto` 选中对和形式的配置上生成（heat t4/t8/t16/t32，Gray-Scott t4/t8）。
  与 batch21 `cur` 对比：`nopair − cur` = 向量 min/max 的收益（只影响 Gray-Scott），`d23 − nopair` = 对和恒等式的收益。

## 包（`sim/` 下 32 个 + 服务器生成 4 个）
与 batch21 相同的 9 个应用配置，加上 heat 8×8 t16，每个都有 T 与 2T：
heat 4×6 t2、8×8 t4、8×8 t8、8×8 t16；Gray-Scott 2×2 t4、4×4 t4、4×4 t8；SWE 8×8 t1、2×2 t4、8×8 t4。
所有包都已通过 numpy 指令级执行器与 `wc.py check`。新的瓦片核文本另外用 `compiler/csl_tile_exec.py` 逐条执行，内部格点与 IR 解释器逐位一致（输入包含 [0,1] 以外的值，用来覆盖 clamp）。
**heat 8×8 t32 请在服务器生成**（numpy 检查超过本地时限）：
```
python3 experiments/batch23/regen.py heateq9pt_8x8_t32
```

## 运行
SDK 2.10 本地模拟器，每包 1 次。请报每包 cycles_max、cycles_min、最大绝对误差，以及每个配置的 (2T − T)/T 稳态每步。
**特别注意**：`@fmaxs(dst, src, 标量)` 和 `@fnegs` 是本批第一次出现的指令形式。如果编译报错，请贴出错误行，并用 `WL_VECTOR_MINMAX=0` 重新生成 Gray-Scott 的包再跑。
结果目录：`experiments/batch23/results_sim_<UTC 时间戳>/`。

## 跑完之后
Table 4 的应用行换成新数（若有提升）；7.2 的应用段写这两项设计改动；7.4 用新的每步模型更新应用部分。batch22（100×100）在本批之后用同一生成器重新生成。
