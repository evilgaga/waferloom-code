# batch 6：batch5 之后的实验（2026-12-01）

batch5 剩余的包照旧跑完；这里是设计改动之后的新包。口径不变：CS-3，8×8 PE（P 组 2×2），片上 tsc 窗，每包两遍。
```
cd experiments/batch6 && REP=1 bash run_all.sh ; REP=2 bash run_all.sh
```


rev（同日晚）：P 组三个 DSR 探针重生成（`tilegen.FLAT_2D` 的开关从未生效，探针被 mem1d 扫描替掉；修后 `stencil_eq.py --no-flat2d` 生成，mem4d 对象 2/3/4 各就位，lint 按规则标 probe_4）。其余 16 包文本不变。`sim6/` 里是同一份。
## 1. 我方包（`packages_hw.txt` 顺序，19 包）

| 组 | 包 | 为什么 | 回答 |
|---|---|---|---|
| P DSR 标定 ×3 | `dsr_probe_{2,3,4}_mem4d` | 一条 `@fmacs` 里恰好 2、3、4 个 mem4d 对象的瓦片核，其余一样。lint 按现在的规则（≤ 3）标 probe_4 失败 | 哪个先 SS≤16 就定了每个 mem4d 的 DSR 代价；L9 的常数从"推的"变成"测的" |
| A rev3 ×12 | 方程 stencil 10 配置 + 2 个 `_1d` | **先于一切：按 batch5 rev1 判决，2-D 瓦片语句不再用 mem4d，改成一条 mem1d 从矩形首元素扫到末元素（`tilegen.FLAT_2D`，长度 (行−1)×行步长+列数）。块的行步长等于宽度时恰好是整块；halo 帧里会多扫行间的 halo 格，写进去的是输出帧的 halo，下一次交换覆盖，核声明 `flat_halo` 允许；CSL 文本执行器对 IR 验证内部格完全一致，只有 halo 格不同。A、B、M 三组任何文件里 mem4d 为 0。** 另有对照手写 stencil 复查后的三处改进：(1) 同一侧的 halo 收发在一个段里一起 post（原来危险检查按视图的包围跨度算，每段只敢挂一个传输，8 个 halo 串成 8 次等待）；(2) 累加器 DSD 每核建一次（原来每条语句重建两次）；(3) 乒乓两帧的两个核共用一个函数体。代码行数 heat 345→285，grayscott 503→385，swe 528→430 | 三个 application 对 Tungsten 的每步周期；对 batch5 rev2 的数就是这三处改进的收益 |
| B rev3 ×2 | `role_chol25d_c4_s02_8x8_{64,128}` | 同 FLAT_2D，`tile_trsmrt` 的 `@fmovs(tm0, tm1)` 现在是两个 mem1d（rev1 报错行 pe.csl:117 就是它） | 2.5D 真机判决 |
| M 内存决策 ×2 | `gemm_generic_cyclic_8x8_128_b16_tiles`、`_f16` | 搜索现在先按每 PE 内存过滤候选（`blockdag.resource_estimate`，数据按驻留块、代码按每 PE 传输与计算数估，校准在 gemm n=128 b=8 的链接失败与 chol n=128 的成功上）。GEMM n=128 b=8 估 44.1 KB 不可行，b=16 估 24.7 KB 可行，lint OK | 通用路径 GEMM n=128 的真机数（batch2 b=8 链接失败，§7.1 这一格一直空着）；f16 对 WaferLLM 19,032 |

## 2. 基线（服务器侧）
同 batch5 README §2 未完成的部分：CereSpMM d05 Nt=16/32 与 plaw12 Nt=8/16/32；社区 LU n=128、256；官方 25-pt 与 EPCC 8×8 Z=64 T=10；Tungsten 三个方程 stencil 的配置核对；`chol_8x8_64_ring` 的数；链接 OOM 包的 size 输出。

## 3. 这轮改了的设计（细节在 ledger §40）
1. 内存可行性进搜索（`wc.py auto`）：不可行的候选排到最后，全部不可行时只出 role 程序。Cholesky n=256 在 8×8 上所有展开候选都不可行（b=8 114 KB，b=16 65 KB），所以 n=256 只有 role 载体，和 batch2 的事实一致。
2. 稠密模型常数重拟合（`experiments/fit_dense.py`）：9 个硅片点，HOP=5、LINK_W=3、TASK=30、瓦片核 ×2.0，rms 对数误差 0.17（lean 集是 1.9–2.3× 乐观）；n=64 的 2D 对 2.5D 判决方向不变。常数集 `cost_dag.SILICON`。
3. 生成代码对照手写代码的复查（A rev3 的三处）。
4. 没做成的：`role_chol_8x8_512` 放不下（§39），16×16 的 role 程序卡在颜色预算（每个源位置一个颜色，h + w ≤ 21），要换成按方向加奇偶的 8 色方案并让源向两侧各发一次，这是 batch7 的设计项。主机流式（home = host）同样顺延。

## 4. 要回传
SS≤16 的报错行（尤其 probe_3 若失败）、链接 OOM 的 size 输出、每包两遍的 csv。
