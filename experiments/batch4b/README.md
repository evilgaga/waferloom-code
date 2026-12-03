# batch 4b：G5–G8 重生成（2026-12-01）

batch4 的四组失败对应三个发射器问题，修法在 `experiments/README_experiments.md` §36。本目录 24 个包全部过执行器、selfcheck 和新的资源 lint。

```
cd experiments/batch4b
REP=1 bash run_all.sh ; REP=2 bash run_all.sh
```

| 组 | 包 | 改了什么 | 仍需服务器提供 |
|---|---|---|---|
| G5 stencil ×10 | 同 batch4 | 内核库按程序实际 opcode 裁剪：stencil 包里不再有 gemm / chol / matvec（matvec 带文件级 `@get_dsr` 显式占用 DSR）；dispatch 只含用到的 case | 若仍 SS≤16：cslc 报错的**文件、函数、行号** |
| G6 sddmm ×2、spgemm ×1 | sddmm n=512 代码从 235 行降到 42 行（估 47 → 37 KB）；补 n=256 两包 | 若 n=512 仍链接失败，n=256 出首数 |
| G7 ring/seg ×9 | dispatch 不再引用未发射的 halo / stencil / transpose / stmt_dispatch；op 38/39 的 `view_dsd` 只在有 view 几何时发射 | ring/seg 的 `.bss` OOM 资源估算解释不了（数据 4.7 KB + 代码 213 行），请给链接器 size / map 输出 |
| G8 role 2.5D ×2 | `-%` `+%` 全部换成 `-` `+` | SS≤16 的报错行 |

资源 lint（`python compiler/csl_lint.py <包>`）：L9 每函数活跃 DSD 估计 ≤ 16，L10 每 PE 内存估计 = 数据 + 语句行 × 56 B ≤ 44 KB，L12 回绕算符。L10 用 batch2/3/4 的链接成败校准：6 个链接失败包全部命中，通过的包无误报。
