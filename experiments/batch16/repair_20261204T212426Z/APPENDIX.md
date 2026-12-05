# batch16 修复附录

记录时间：2026-12-04 21:41:43 UTC

## 原始与修复目录

- 原始失败及 FP32 对照：`/home/caesar/workspace/agent/waferloom-code/experiments/batch16/results_sim_20261204T210254Z/`
- 本次修复：`/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z`
- 已同步的生成包：`/home/caesar/workspace/agent/waferloom-code/experiments/batch16/hw/`

## 每包验证文件

| 包 | 模拟器目录 |
|---|---|
| spmm_d05_N8_f16_design_xp1 | `/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/aligned/spmm_d05_N8_f16_design_xp1` |
| spmm_d05_N8_f16_design_xp4 | `/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/09_aligned_xp4` |
| spmm_d05_N8_f16_plain_chain_xp1 | `/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/aligned/spmm_d05_N8_f16_plain_chain_xp1` |
| spmv_d05_N1_f16_design_xp4 | `/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/aligned/spmv_d05_N1_f16_design_xp4` |

每个目录的 run.log 保存片上周期；validation_fp16.json 保存完整检查指标；alignment_changes.json 保存每个 PE 的旧偏移、块长度、新偏移。aligned/ 下的 INPUT_EQUIVALENCE.json 检查所有原始块内容不变。xp4 的 EQUIVALENCE_TO_VALIDATED.json 确认回填的原文件名版本与实测副本的 64 个 PE 源码完全一致。

## 复现命令

```bash
ssh cer-usn-01
cd /home/caesar/workspace/agent/waferloom-code/experiments/batch16/hw/spmm_d05_N8_f16_design_xp4
PATH=/software/cerebras/cs_sdk-2.10:$PATH no_proxy="*" timeout -k 15 600 bash build.sh
/home/caesar/workspace/venv/cs_appliance_sdk_210/bin/python /home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/validate_fp16.py "$PWD"
```

build.sh 产生输出后必须执行后面的数值检查；原 host 本身只打印误差，不能只用其退出码认定数值 PASS。正式复测关闭了 simulator trace 以节省空间；原始失败 trace 保留在原运行目录。

## 参考算术

validate_fp16.py 复用包中 prog.json/routes.json 的指令和路由回放，使用 FP16 存储，逐操作舍入；SpMM 的 FMA 使用 float64 求一次乘加后舍入至 FP16。SpMV 依据其 scalar multiply/add 分别舍入参考，通过 512/512 个输出；若错误地使用融合 FMA 参考，会有 214 个不同，最大差异 0.015625。该 CPU 回放是正确性参考，不是设备性能测量。

## 真机任务与控制器

全部 15 次运行于 2026-12-04T22:13:39.507757+00:00 完成。下表列出每次独立会话的证据；wall_seconds 包含排队及主机开销，不是内核耗时。

| 包 | 次数 | cycles max / min | 主机墙钟秒 | 作业 ID |
|---|---:|---:|---:|---|
| SpMM FP16 design xp1 | 1 | 14967 / 14438 | 500.7 | `wsjob-bfzz2lhhzjaa3qxwyqrmkm` |
| SpMM FP16 design xp1 | 2 | 14967 / 14438 | 560.69 | `wsjob-sgfqcovvtnowqqacaxuxrg` |
| SpMM FP16 design xp1 | 3 | 14967 / 14438 | 560.83 | `wsjob-njp7obfxwxgkvfssnzhrzc` |
| SpMM FP16 design xp4 | 1 | 17315 / 15092 | 260.65 | `wsjob-rrqmqfzhkcvdwawjhd8evx` |
| SpMM FP16 design xp4 | 2 | 17315 / 15092 | 130.62 | `wsjob-35tkeegxyrqabq2625xdek` |
| SpMM FP16 design xp4 | 3 | 17315 / 15092 | 200.62 | `wsjob-dzeet6zrwfny6waf26zkmg` |
| SpMM FP16 plain chain xp1 | 1 | 16454 / 15176 | 510.63 | `wsjob-7nm5caebvv24efvs7oaard` |
| SpMM FP16 plain chain xp1 | 2 | 16454 / 15176 | 440.66 | `wsjob-emvu47geaiftp7r9wjcz89` |
| SpMM FP16 plain chain xp1 | 3 | 16454 / 15176 | 560.67 | `wsjob-kuhjxtfwaib5ud5gkzc9xh` |
| SpMV FP16 design xp4 | 1 | 13227 / 11480 | 510.68 | `wsjob-rg5yvbdmr5sxtqgps5jxe6` |
| SpMV FP16 design xp4 | 2 | 13227 / 11480 | 450.65 | `wsjob-enygeiwj4rbfxylhcskeay` |
| SpMV FP16 design xp4 | 3 | 13227 / 11480 | 460.67 | `wsjob-733qhxlsed4ebzcdstk52g` |
| SpMM FP32 design xp4 对照 | 1 | 21544 / 18851 | 320.83 | `wsjob-djgnagdjef4yl3qxgt4uyc` |
| SpMM FP32 design xp4 对照 | 2 | 21544 / 18851 | 390.79 | `wsjob-y99tzt7ceqmkdv24jffket` |
| SpMM FP32 design xp4 对照 | 3 | 21544 / 18851 | 260.77 | `wsjob-9enqqwqun46kuy2cfmvjfq` |

完整结果：`/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/hardware/VERIFIED_RESULTS.json`。每次 repNN/ 目录保存 store_device.npy、校验 JSON、run.log 和 sdk_job.json；已核对 15 个不同作业 ID、15 个 SESSION_CLOSED 标记和 15 个结果数组。

## 完整数值检查 JSON

```json
[
  {
    "package": "spmm_d05_N8_f16_design_xp1",
    "label": "SpMM design xp1",
    "status": "PASS",
    "mode": "simulator",
    "dtype": "f16",
    "cycles_max": 14323,
    "cycles_min": 13801,
    "checked": 4096,
    "max_abs_vs_f32": 0.024837493896484375,
    "relative_l2_vs_f32": 0.0006368739003835763,
    "exact_half_reference": "FMA",
    "half_reference_mismatches": 0,
    "old_store_bytes": 3436,
    "new_store_bytes": 3436,
    "path": "/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/aligned/spmm_d05_N8_f16_design_xp1"
  },
  {
    "package": "spmm_d05_N8_f16_design_xp4",
    "label": "SpMM design xp4",
    "status": "PASS",
    "mode": "simulator",
    "dtype": "f16",
    "cycles_max": 16388,
    "cycles_min": 14459,
    "checked": 4096,
    "max_abs_vs_f32": 0.024837493896484375,
    "relative_l2_vs_f32": 0.0006368739003835763,
    "exact_half_reference": "FMA",
    "half_reference_mismatches": 0,
    "old_store_bytes": 3442,
    "new_store_bytes": 3448,
    "path": "/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/09_aligned_xp4"
  },
  {
    "package": "spmm_d05_N8_f16_plain_chain_xp1",
    "label": "SpMM plain CSR chain xp1",
    "status": "PASS",
    "mode": "simulator",
    "dtype": "f16",
    "cycles_max": 15885,
    "cycles_min": 14388,
    "checked": 4096,
    "max_abs_vs_f32": 0.030405044555664062,
    "relative_l2_vs_f32": 0.0006549466718076039,
    "exact_half_reference": "FMA",
    "half_reference_mismatches": 0,
    "old_store_bytes": 3310,
    "new_store_bytes": 3312,
    "path": "/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/aligned/spmm_d05_N8_f16_plain_chain_xp1"
  },
  {
    "package": "spmv_d05_N1_f16_design_xp4",
    "label": "SpMV design xp4",
    "status": "PASS",
    "mode": "simulator",
    "dtype": "f16",
    "cycles_max": 12452,
    "cycles_min": 10839,
    "checked": 512,
    "max_abs_vs_f32": 0.022914886474609375,
    "relative_l2_vs_f32": 0.0006775981394079461,
    "exact_half_reference": "separate multiply/add",
    "half_reference_mismatches": 0,
    "old_store_bytes": 1650,
    "new_store_bytes": 1656,
    "path": "/home/caesar/workspace/agent/waferloom-code/experiments/batch16/repair_20261204T212426Z/aligned/spmv_d05_N1_f16_design_xp4"
  }
]
```

## 回归测试

```text
..
----------------------------------------------------------------------
Ran 2 tests in 0.183s

OK
```

## 修改边界

未提交 Git commit 或推送。工作区原有的 SYNC_RECV、SYNC_TAIL_SEND 等用户修改保持原状；本次生成器修改仅涉及 Store 对齐参数及 FP16 sparse 调用处。失败诊断副本不作为正式结果。
