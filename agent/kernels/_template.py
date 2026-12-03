"""
Kernel plugin template -- the ONLY file the coding agent writes.  Copy, fill the three members, run

    python agent/harness.py agent/kernels/<name>.py --grid 8x8 --n 64 --b 8 --out /tmp/h_<name>

The compiler takes everything else from here: mapping (which PE owns which block), communication (derived from
the block dependencies), fabric lowering, CSL.  The plugin must NOT mention PEs, grids, routes, colors or CSL.
"""
import numpy as np
from blockdag import BlockDAG
from tilegen import Kernel, sqrt

NAME = "template"                              # short token, used in package names

# ---------------------------------------------------------------- 1. block equations  (IR0 -> seed of IR1)
def build_dag(nb: int, b: int) -> BlockDAG:
    """nb x nb blocks of b x b.  Write the algorithm as sequential block-level statements:
         g.op(<kernel name>, [input blocks], [output blocks], flops=<float>)
       A block is ('Name', i, j) -- names are single tokens WITHOUT underscores.  An output that also appears among
       the inputs is updated in place.  Declare every block that must be present before the first op with g.input(...).
       Dependencies come from the statement order (RAW / WAW / WAR); do not order anything else by hand."""
    g = BlockDAG(NAME)
    A = lambda i, j: ("A", i, j)
    for i in range(nb):
        for j in range(nb): g.input(A(i, j))
    # ... g.op("myop", [A(i, k), A(k, j), A(i, j)], [A(i, j)], flops=2.0 * b ** 3)
    return g

# ---------------------------------------------------------------- 2. tile kernels  (scalar loop IR, vectorised by tilegen)
def k_myop(shapes) -> Kernel:
    """shapes = [(rows, cols)] per array in the ORDER the op passes them: outputs first, then inputs that are not
       outputs.  Kernel(name, {array: ndim}, {dim: size}).  Loops: `with K.loop("i", lo, hi)`, bounds are affine
       strings in the dims and enclosing loop variables ("k+1", "b-1").  Statements: K.assign(target, expr) with
       + - * / and sqrt().  Each vectorised statement becomes one DSD builtin; a statement whose target and a read of
       the same array move differently along the loop variable stays scalar (loop-carried)."""
    b = shapes[0][0]
    K = Kernel(f"myop_b{b}", {"C": 2, "A": 2, "B": 2}, {"b": b})
    C, A, B = K.A("C"), K.A("A"), K.A("B")
    with K.loop("i", 0, "b"):
        with K.loop("k", 0, "b"):
            with K.loop("j", 0, "b"):
                K.assign(C("i", "j"), C("i", "j") + A("i", "k") * B("k", "j"))
    return K

KERNELS = {"myop": k_myop}                      # every op name used in build_dag -> its constructor

# ---------------------------------------------------------------- 3. reference  (independent of 1 and 2)
def reference(n: int, b: int):
    """returns (mats, want).  mats: array name -> (i, j) -> the initial b x b block (float32).
       want: block tuple -> the expected final b x b block, or None for blocks that are not checked."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n)).astype(np.float32)
    blk = lambda M: (lambda i, j: M[i*b:(i+1)*b, j*b:(j+1)*b])
    ref = A.astype(np.float64)                   # ... compute the answer with numpy / LAPACK in float64
    want = lambda x: ref[x[1]*b:(x[1]+1)*b, x[2]*b:(x[2]+1)*b].astype(np.float32) if x[0] == "A" else None
    return {"A": blk(A)}, want
