# sim8：载体形式 A/B（2026-12-02）

三组，都是"同一个包换一种形式"，模拟器口径同 sim6（`DIALECT=sim bash run_all.sh` 在 1.4.0；`DIALECT=hw` 在 cs_sdk-2.10）。

| 组 | 包 | 对照 | 回答 |
|---|---|---|---|
| K 瓦片核形式 ×12 | batch7 的 12 个 stencil 配置加 `_scalar`：`tilegen.KERNEL_FORM = "scalar"`，更新核是一个循环体，9 项在寄存器里累加后存一次（`AccChain`），没有 DSD 建立开销 | batch7 同名包（vector 形式） | 每包的差就是核形式；由它定 `tilegen.O_TERM` / `O_DSD`，然后 `KERNEL_FORM = "auto"` 按代价选。模型现在说 2×2 格 vector 154 对 scalar 425，1×1 格 scalar 略胜；batch4 G3 说 DSD 形式在硅上比模型慢 2.3–2.6×，所以这组决定小瓦片走哪边 |
| G GEMV 树 ×5 | sim6 E/C 的五个 GEMV 包加 `_syncfused`：归约层的融合接收改成阻塞 `@faddh(y, y, fin)` 与阻塞加转发 `@faddh(fout, fin, y)`，持有者整层是直线代码、没有任务（MeshGEMV 的形式） | sim6 的 380 / 473 / 583（n=64）、1,508 / 1,719（n=512） | 载体差距里"协议形式"那一份；WaferLLM n=64 238.6、n=512 1,752.3 是真机数 |
| C Cholesky ×1 | `chol_generic_cyclic_8x8_64_tiles_taskproto_sync`：展开载体的落地接收改成阻塞形式（§46） | CS-3 68,444；sim-2.10 66,608 | 同步接收在非 stencil 载体上的影响，也是 `cost_dag` 同步接收常数的标定点 |

K 组 lint 全过，G、C 组 lint 全过，执行器全对。
