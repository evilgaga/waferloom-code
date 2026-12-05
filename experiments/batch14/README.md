# batch14：Gray-Scott / SWE 去掉字段打包（nobundle）

## 为什么
batch10/11 的 Gray-Scott 与 SWE 包在 SDK 2.10 编译器上报 SS>16（寄存器超限）：
字段打包（`WL_BUNDLE_FIELDS=1`）给每个字段生成一个 `mem4d_dsd` 的光晕视图，
两个以上同时活跃就超过 16 个段寄存器。SDK 1.4 模拟器不检查这一限制，所以模拟器上能跑。

## 改了什么
- `stencil_eq.py`：`WL_BUNDLE_FIELDS` 默认改为 0（不打包），每个字段单独收发光晕。
- `compiler/csl_lint.py`：新增 L14，两个以上 `@get_dsd(mem4d_dsd` 视图即报错；batch10 的 GS/SWE 包会被报出，本批全部通过。

## 包
`hw/` 下 16 个包：8 个配置，每个配置一个真机版和一个 `_sim` 版。

| 配置 | 用途 |
| --- | --- |
| grayscott_2x2_t4_T10 | Table 4 对 Tungsten 的主行 |
| grayscott_2x2_t4_T20 | T 加倍，算稳态每步周期 |
| grayscott_4x4_t4_T10 / 4x4_t8_T10 | 规模扩展 |
| swe_8x8_t1_T50 | Table 4 对 Tungsten 的主行 |
| swe_8x8_t1_T100 | T 加倍 |
| swe_2x2_t4_T50 / 8x8_t4_T50 | 规模扩展 |

## 怎么跑
```
bash experiments/batch14/run_all.sh      # 或按 packages_hw.txt / packages_sim.txt 逐个跑
```
真机版在 CS-3（SDK 2.10）上跑；`_sim` 版在 SDK 模拟器上跑，和 batch11 的 SDK 1.4 数据对照，
确认去掉打包没有变慢。每个包 3 次，报告最大 PE 的 tsc 周期中位数。
结果目录：`experiments/batch14/results_<cs3|sim>_<UTC 时间戳>/`。

## 重新生成
`python experiments/batch14/regen.py [配置名...]`（约 1 分钟/配置）。
