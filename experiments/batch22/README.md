# batch22：应用改用 100×100 PE（SDK 2.10 模拟器，对 Tungsten 100×100）

## 目的
论文 Table 4 的应用部分改用 100×100 计算 PE，与已经测完的 Tungsten 100×100 基线（tungsten_apps_100x100，9 个配置）对齐。
batch21 在小网格上给出了当前 lowering 的数（heat t2 每步 496，SWE t1 每步 601）。之前 heat 100×100 的真机数（旧 lowering）每步约 1,182，说明每步开销可能随 PE 数增长。本批先用一个探测确认这一点，再跑全部配置。

## 生成（在服务器上）
本地生成不了：一个 100×100 包的 numpy 指令级检查超过 3 分钟。请在**主工作树更新到最新提交**后生成（需要 `UNROLL_SCALAR`、`SEND_BUF_WORDS`、`merge_trivial`，否则会退回旧 lowering）：
```
python3 experiments/batch22/regen.py heateq9pt_100x100_t2      # P：探测，先跑
python3 experiments/batch22/regen.py                           # 其余 12 个
```
包输出到 `experiments/batch22/sim/<名字>/`，生成日志里的 `OK` 表示通过 numpy 执行器与 `wc.py check`。

## 包（14 个，`_sim` 方言，T 与 2T）
| 部分 | 配置（100×100 PE） | 全局网格 | T / 2T |
|---|---|---|---|
| P | heat t2 | 200×200 | 30 / 60 |
| A | heat t4 | 400×400 | 30 / 60 |
| A | heat t8 | 800×800 | 30 / 60 |
| A | Gray-Scott t4 | 400×400 | 10 / 20 |
| A | Gray-Scott t8 | 800×800 | 10 / 20 |
| A | SWE t1 | 100×100 | 50 / 100 |
| A | SWE t4 | 400×400 | 50 / 100 |

**探测的判断**：heat t2 的稳态每步 (T60 − T30)/30
- 接近 batch21 的 496 → 每步开销不随 PE 数增长，直接跑 A；
- 明显更大（例如 >700）→ 先报告探测结果，A 暂缓。

## 探测结果与放行（2026-12-06）
探测在 CS-3 真机上跑完：T30 27,077，T60 54,255，误差 0，每步 905.9（>700）。模型把增长归因于 heat 的周期边界：回绕 halo 要穿过整行或整列。
- **放行 Part A 的 Gray-Scott 和 SWE**（反射边界和零边界，没有回绕边，8 个包）：
  ```
  python3 experiments/batch22/regen.py grayscott swe
  ```
  如果 batch23 显示 `@fmaxs` 编译失败，Gray-Scott 用 `WL_VECTOR_MINMAX=0 python3 experiments/batch22/regen.py grayscott` 重新生成。
- **heat 三个配置（t2/t4/t8）不再在本批生成**，改用折叠放置，见 `experiments/batch24/README.md`。
  注意：现在的生成器默认对 heat 折叠放置，在本批重新生成 heat 得到的就是 batch24 的包。

## Tungsten（Labs simfabric，100×100）
已有 9 个配置（heat t2 T30/T60、t4 T30、t8 T30，Gray-Scott t4/t8 T10，SWE t1 T50/T100、t4 T50）。请补 2T，用来算稳态每步：
- heat t4 T60、heat t8 T60
- Gray-Scott t4 T20、t8 T20
- SWE t4 T100

参数与 tungsten_apps_100x100 相同，只改步数（heat 的 niter、Gray-Scott 的 NITER、SWE 的 NSTEP）。计时口径不变：所有计算 PE 首条到末条指令的最大值。

## 运行
SDK 2.10 本地模拟器，`PATH=.../cs_sdk-2.10 timeout <足够长> bash build.sh`（无 `--cmaddr`）。10,000 PE 的模拟较慢（Tungsten 的 SWE t4 用了 3.4 小时），每包 1 次即可（模拟器确定性）。
请报：每包 cycles_max、cycles_min、最大绝对误差、墙钟时间；每个配置的 (2T − T)/T 稳态每步。
结果目录：`experiments/batch22/results_sim_<UTC 时间戳>/`。

## 跑完之后
Table 4 的应用行换成 100×100 的 7 行（heat ×3、Gray-Scott ×2、SWE ×2），小网格的 batch21 数据留作趋势说明。
