# -*- coding: utf-8 -*-
"""
一个可以自己运行的完整示例：    python examples/syrk_example_zh.py

算法：下三角 SYRK      C <- C - A * A^T
      A 是 n x k，C 是 n x n，只计算 C 的下三角（块下标 i >= j），
      最后用本文件自定义的一个块核把每个对角块的严格上三角清零。

本文用到的词汇
  n, k    : 问题的"轴"及其长度。C 的行和列都沿 n 轴，A 的行沿 n 轴、列沿 k 轴。
            轴长在编译期必须已知：整个数据流是静态的（谁发给谁、发多少字，都在编译期确定）。
  块 (tile): 矩阵被切成的小矩形。一个块就是"住在一个 PE 上、在 PE 之间传送、被一个块核处理一次"的基本单位。
  块长    : 每个轴上块的边长，例如 tile = {"n": 8, "k": 16} 表示 C 的块是 8 x 8，A 的块是 8 x 16。
            块长【不由你决定】：编译器对每个轴分别在 {4, 8, 16, 32} 里搜索，因为它在并行度、通信量、每 PE 内存
            之间做权衡。
  块数    : 每个轴上有多少块 = 轴长 / 块长，例如 counts = {"n": 8, "k": 2}。块下标 i, j 在 0..块数-1 里取值。
  块名    : 三元组 ("A", i, j)：矩阵 A 的第 i 行块、第 j 列块。
  op      : 一次块级操作：块核名字、输入块、输出块、浮点次数（只给代价模型用）。
            输出块同时出现在输入里 = 原地更新。
  h, w    : 使用的 PE 网格（h 行 x w 列个 PE）。这是你给的资源预算。
  PE      : 晶圆上的一个处理单元，用 (行, 列) 标识。

你只写三样东西（下面的 1、2、3）。其余全部由编译器推导：op 之间的依赖、每个块住在哪个 PE、步序、
所有通信（谁把哪个块发给谁）、fabric 路由 / color / 队列、每个块核的向量化 CSL、每个 PE 的程序、
主机脚本，以及在 numpy 执行器里的指令级校验。
"""
import os, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # wafer_compiler 目录
sys.path.insert(0, ROOT)
import numpy as np
import autogen            # 一次调用的驱动：搜索块长和放置 -> 生成 -> 校验
import blockdag as BD     # BlockDAG：块级方程的前端
import tilegen as TG      # Kernel / LIBRARY：用标量循环写的块核，由编译器向量化


# ============================================================================================================
# 1. 算法：块级方程。
#    写成 (counts, tile) 的函数，编译器会对每个候选块长调用一次。
#    函数体是普通 Python，只有 g.input(...) 和 g.op(...) 会被记录下来。
# ============================================================================================================
def syrk_equations(counts, tile):
    # counts = {轴: 块数}，tile = {轴: 块长}。
    # nb：n 轴上的块数（C 的行/列块数，也是 A 的行块数）；kb：k 轴上的块数（A 的列块数）
    # b：n 轴的块长（C 的块是 b x b）；bk：k 轴的块长（A 的块是 b x bk）
    nb, kb, b, bk = counts["n"], counts["k"], tile["n"], tile["k"]
    g = BD.BlockDAG("syrk")                      # 新建一组方程；"syrk" 只是标签
    # 声明计算开始前就存在的块（输入）。A 的全部 nb x kb 个块；C 只有下三角（j <= i 的块 (i, j)）。
    # 后面任何 op 读到的块，要么在这里声明过，要么由更早的 op 产生。
    g.input(*[("A", i, kk) for i in range(nb) for kk in range(kb)],
            *[("C", i, j) for i in range(nb) for j in range(i + 1)])
    # 方程本身，按【顺序】写（依赖关系就是从这个顺序推出来的）：
    #   对每个 kk：  C_ij <- C_ij - A_i,kk * (A_j,kk)^T     对所有 i >= j
    # g.op(块核名, [输入块], [输出块], 浮点次数)
    #   块核名  : 选择块核。"gemm_nt" 表示 C -= A * B^T；"syrk" 是同一个核，用在对角块上——
    #             单独起名是为了以后代价模型可以给它单独定价。
    #   输入块  : 顺序要和块核的数组顺序对上（先输出后输入）：核 'gemm_nt' 的数组是 C, A, B，
    #             所以 op 的块顺序是 [C（输出）, A, B] = 先列输出，再列还没出现过的输入。
    #   浮点次数: 只给代价模型用（b x bk x b 的乘加是 2*b*b*bk）
    for kk in range(kb):
        for i in range(nb):
            for j in range(i + 1):
                g.op("syrk" if i == j else "gemm_nt",
                     [("A", i, kk), ("A", j, kk), ("C", i, j)],   # 输入：A_i,kk、A_j,kk、以及正在被更新的 C 块
                     [("C", i, j)],                               # 输出：同一个 C 块（原地更新）
                     2 * b * b * bk)
    # 最后把每个对角块的严格上三角清零（让结果严格是下三角）。
    for i in range(nb):
        g.op("tril", [("C", i, i)], [("C", i, i)], b * b)         # "tril" 在第 2 节定义
    return g


# ============================================================================================================
# 2. 库里没有的块核，用标量循环写（"tile IR"）。
#    你逐元素地描述【一个块】的计算做什么；编译器决定哪个循环变成向量（DSD）指令、证明合法、生成 CSL。
#    库里已有的核（gemm_add/sub, gemm_nt, syrk, chol, trsm, trsmrt, lu, trsm_lu, trsm_ru）不用写。
# ============================================================================================================
def k_tril(shapes):
    # 块核构造函数收到的是各数组的【实际形状】，按参数顺序排列的 [(行数, 列数)]，
    # 因为编译器会对遇到的每一种块形状各实例化一次（一般情况下块是矩形）。
    # Kernel(name, arrays, dims)
    #   name   : op 名加上形状（每个实例的名字必须唯一）
    #   arrays : {"C": 2} -> 一个叫 C 的二维数组。这个字典的【顺序】就是生成函数的参数顺序，
    #            必须和 op 的 [输出 + 输入] 对上。
    #   dims   : 循环边界里用到的符号尺寸；这里只有 b（对角块是方的）
    b = shapes[0][0]
    K = TG.Kernel(f"tril_{b}", {"C": 2}, {"b": b})
    C = K.A("C")                                 # 访问器：C("i", "j") 就是元素 C[i][j]
    with K.loop("i", 0, "b"):                    # for i in [0, b)
        with K.loop("j", "i+1", "b"):            # for j in [i+1, b)  —— 边界可以是外层循环变量的仿射式
            K.assign(C("i", "j"), 0.0)           # C[i][j] = 0        —— 编译器会把它变成每行一条 @fmovs
    return K

TG.LIBRARY["tril"] = k_tril                      # 按 op 名注册，编译器靠名字找到它


# ============================================================================================================
# 3. 测试数据和参考答案（numpy）。编译器不知道一个新算法"算对"是什么意思，所以输入和期望输出由你给；
#    它们会变成包里的 initial_store.json 和 expected_store.json，机器上的 run.py 据此比较。
#    data(sizes, tile) -> (inputs, expected)
#       inputs   : {矩阵名: 形状由 axes 决定的数组}   —— 块 ("A", i, j) 取自 inputs["A"] 的第 (i, j) 个 b x bk 块
#       expected : {矩阵名: 数组}                     —— 该矩阵每个块在计算结束时的值（只比较各 PE 拥有的块）
# ============================================================================================================
def syrk_data(sizes, tile):
    rng = np.random.default_rng(0); n, k = sizes["n"], sizes["k"]
    A = rng.standard_normal((n, k)).astype(np.float32)
    C0 = rng.standard_normal((n, n)).astype(np.float32)            # C 的初值
    Cref = np.tril(C0.astype(np.float64) - A.astype(np.float64) @ A.astype(np.float64).T).astype(np.float32)
    return {"A": A, "C": C0}, {"C": Cref}


# ============================================================================================================
# 编译。autogen.compile(...) 依次做：
#   对每个轴的块长 ∈ (4, 8, 16, 32) 和放置 ∈ (cyclic, blocked) 的每种组合：     —— 映射层的搜索
#       按这组块数生成方程，在 h x w 网格上调度，挂上块核，
#       给调度定价（块核用 tilegen 的代价模型，通信用 DAG 模型）
#   取最便宜的一个，降成 fabric 路由和每 PE 程序，把包写到 `out`，
#   用 data(sizes, tile) 填 initial/expected 存储，在 numpy 执行器里跑这个包。
# 这里由你设定的参数：
#   sizes      问题的轴和轴长；   axes   每个矩阵的行、列各沿哪个轴
#   h, w       PE 网格；   tiles  方程里用到的块核名；
#   arch       "wse3-hw"（CS-3 方言）或 "wse3-sim-1.4"（模拟器方言）
# ============================================================================================================
if __name__ == "__main__":
    sizes = {"n": 64, "k": 32}                       # C 是 n x n，A 是 n x k
    axes = {"A": ("n", "k"), "C": ("n", "n")}        # 每个矩阵的行、列沿哪个轴
    h, w = 8, 8
    best, out, err = autogen.compile(
        syrk_equations, sizes, axes, h, w,
        tiles=["gemm_nt", "syrk", "tril"],
        data=syrk_data,
        out=os.path.join(ROOT, "experiments", "examples", f"syrk_zh_{h}x{w}_{sizes['n']}x{sizes['k']}"),
        arch="wse3-hw")
    print(f"\n选中的块长 {best['tile']}（C 的块 {best['shapes']['C']}，A 的块 {best['shapes']['A']}），放置={best['placement']}")
    print(f"指令级校验（numpy 执行器运行生成的程序）：最大绝对误差 {err:.2e}")
    print(f"下一步：把 {out} 拷到装有 Cerebras SDK 的机器上，运行   bash build.sh   "
          f"（run.py 会打印同样的最大绝对误差和周期数）")
