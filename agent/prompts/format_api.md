# 提交一种新的稀疏瓦片格式（driver format）

你只写**一个文件**：`kernelgen.DriverFormat` 的一个子类。你不写 PE 程序、不写路由、不写同步，也不写任何内核函数——
内核（CSL 文本、执行器语义、代价）由 `kernelgen.Spec` 从你描述的"怎么打包、怎么遍历非零"派生出来，
SpMV / SpMM / SDDMM / SpGEMM 每条语句都会自动得到用你的格式的内核。裁判是 `agent/format_harness.py`。

## 必须实现

```python
import numpy as np
from kernelgen import DriverFormat

class MyFormat(DriverFormat):
    name = "myfmt"                                   # 小写字母数字；进包名和内核名

    def pack(self, tile: np.ndarray) -> np.ndarray:
        """稠密 f32 瓦片 (nrows x ncols) -> 一维 f32 向量。整数（行号、列号、长度）直接放在 f32 里，
        2^24 以下精确。你定义布局；下面三个方法必须和它一致。"""

    def csl_header(self, d: str) -> list[str]:
        """CSL 语句列表：从 store[d..] 的头部读出常量（const xxx: i16 = @as(i16, store[d + k]);）。
        d 是一个 i16 变量名，瓦片在 store 里的起始偏移。"""

    def csl_loop(self, body: list[str]) -> list[str]:
        """CSL 语句列表：把 body 包在遍历非零的循环里。进入 body 时必须已经定义
             const r: i16   当前非零的行（瓦片内）
             const c: i16   当前非零的列（瓦片内）
             const v: f32   值
             k    (i16)     当前非零在你的布局里的序号（SDDMM 的输出按这个序号存值；要求 0..stored-1 各出现一次）
        只能用 store[...] 读；可以用 var/const/while/if；不能定义新的 fn。"""

    def py_iter(self, s: np.ndarray, d: int):
        """python：对 s[d:] 里的打包瓦片，yield (r, c, v, k)，顺序和语义与 csl_loop 完全一致。
        这是执行器用的——它必须和 CSL 一字不差地等价，harness 会用它检查 pack 的往返。"""

    # 代价模型（可选，默认 csr 的常数）
    def per_nnz(self) -> float: ...      # 每个存储条目（含填充）的周期
    def per_row(self) -> float: ...      # 每行结构的周期
    def stored(self, st) -> float: ...   # 存储条目数（含填充），st = sparse.tile_stats(tile)：
                                         # nnz, rows, cols, avg_row, cv_row, L(最长行), ndiag, dia_pad, ell_pad
```

## 填充与零

填充条目可以 yield（v = 0, c 任意合法列），但要算进 `stored`，代价会按 stored 算。
不能 yield 瓦片之外的 r/c。

## 裁判做什么（按顺序，第一个失败处停下）

1. `load`：导入文件，找到唯一的 DriverFormat 子类。
2. `roundtrip`：随机瓦片（均匀随机、幂律行、带状、空行、全零）→ pack → py_iter 还原 → 必须等于原瓦片；k 必须是 0..stored-1 的一个排列。
3. `kernels`：用 `kernelgen.Spec` 生成 SpMV / SpMM(N=8) / SDDMM(K=8, 你的格式做掩码) / SpGEMM(你的格式做 A，csr 做 B) 的内核，
   在打包存储上跑 `run()` 对比 numpy 参考（误差 ≤ 1e-4）。
4. `csl`：生成的 CSL 文本过 `compiler/csl_lint.py` 的规则（只检查文本，不编译）。
5. `package`：4×4、n=128 的 SpMV 包（`tensor_stmt.py gen --what spmv --format <你的名字>`），指令级执行器 vs 期望存储 ≤ 1e-4，整包 lint。
6. `cost`：在三个矩阵上和 csr/coo/ell/dia 的模型代价并排打印（不判 pass/fail，给你看你的格式在哪赢）。

报告在 `DIR/report.json`。全部通过的格式用 `kernelgen.register_format()` 注册后，`--format auto` 会把它当候选。

## 硬件是最终裁判

模型常数是占位的。通过 harness 只说明"对"，不说明"快"；包会进 batch 的硬件队列。
