"""
A complete example you can run yourself:    python examples/syrk_example.py

The algorithm: lower-triangular SYRK      C <- C - A * A^T        (A, C are n x n; only the lower triangle of C,
blocks with i >= j, is computed), followed by zeroing the strictly-upper triangle of every diagonal block with a
tile kernel defined in this file.

Vocabulary used below
  n      : the matrix size (n x n).  Must be known at compile time: the whole dataflow is static.
  b      : the TILE (block) size.  Every matrix is cut into b x b tiles; one tile is the unit that lives on a PE,
           is sent between PEs, and is processed by one call of a tile kernel.  b is NOT chosen by you: the
           compiler searches it (4, 8, 16, 32) because it trades parallelism / communication / per-PE memory.
  nb     : the number of tile rows (or columns) = n / b.  Block indices i, j, k run over 0 .. nb-1.
  block  : a tile named by a tuple ("A", i, j): the i-th tile row, j-th tile column of matrix A.
  op     : one tile-level operation: a kernel name, its input blocks, its output blocks, and a flop count used
           only by the cost model.  An output that also appears among the inputs is updated IN PLACE.
  h, w   : the PE grid used (h rows x w columns of PEs).  A resource budget you give.
  PE     : one processing element of the wafer; identified by (row, column).

You write three things (1, 2, 3 below).  The compiler derives everything else: dependencies between ops,
which PE owns which tile, the order of the steps, every communication (who sends which tile to whom), the fabric
routes / colors / queues, the vectorised CSL for every tile kernel, the per-PE programs, the host script, and an
instruction-level check in a numpy executor.
"""
import os, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # the wafer_compiler directory
sys.path.insert(0, ROOT)
import numpy as np
import autogen            # the one-call driver: search block size & placement -> emit -> check
import blockdag as BD     # BlockDAG: the block-equation front end
import tilegen as TG      # Kernel / LIBRARY: tile kernels written as scalar loops, vectorised by the compiler


# ============================================================================================================
# 1. THE ALGORITHM as block equations.
#    Written as a function of (nb, b) so the compiler can call it once per candidate block size.
#    The body is ordinary Python; only g.input(...) and g.op(...) are recorded.
# ============================================================================================================
def syrk_equations(counts, tile):
    # counts = {axis: number of tiles}, tile = {axis: tile length}; SYRK has two axes: n (rows/cols of C, rows of A)
    # and k (columns of A).  Tiles of C are bn x bn, tiles of A are bn x bk.
    nb, kb, b = counts["n"], counts["k"], tile["n"]; bk = tile["k"]
    g = BD.BlockDAG("syrk")                      # a new equation set; "syrk" is just its label
    # Declare the blocks that exist BEFORE the computation starts (the inputs).  A has all nb x nb tiles;
    # C only its lower triangle (tile (i, j) with j <= i).  Anything a later op reads must be declared here or
    # be produced by an earlier op.
    g.input(*[("A", i, k) for i in range(nb) for k in range(kb)],
            *[("C", i, j) for i in range(nb) for j in range(i + 1)])
    # The equations themselves, in SEQUENTIAL order (dependencies are derived from this order):
    #   for every k:  C_ij <- C_ij - A_ik * (A_jk)^T   for all i >= j
    # g.op(kernel name, [input blocks], [output blocks], flops)
    #   kernel name : selects the tile kernel ("gemm_nt" = C -= A * B^T; "syrk" is the same kernel, used on the
    #                 diagonal tiles -- a separate name so a cost model may price it differently later)
    #   input blocks: in the order the kernel expects its arrays AFTER the outputs (kernel 'gemm_nt' has arrays
    #                 C, A, B -> op blocks are [C (output), A, B] = outputs first, then the inputs not already listed)
    #   flops       : only for the cost model (2 b^3 for a b x b x b multiply-add)
    for k in range(kb):
        for i in range(nb):
            for j in range(i + 1):
                g.op("syrk" if i == j else "gemm_nt",
                     [("A", i, k), ("A", j, k), ("C", i, j)],     # inputs: A_ik, A_jk, and the C tile being updated
                     [("C", i, j)],                               # output: the same C tile (in-place update)
                     2 * b * b * bk)
    # Finally zero the strictly-upper part of each diagonal tile (so the result is exactly lower-triangular).
    for i in range(nb):
        g.op("tril", [("C", i, i)], [("C", i, i)], b * b)         # "tril" is defined in section 2
    return g


# ============================================================================================================
# 2. A TILE KERNEL the library does not have, written as scalar loops (the "tile IR").
#    You describe what ONE b x b tile computation does, element by element; the compiler decides which loop
#    becomes the vector (DSD) instruction, proves it legal, and emits CSL.  Kernels the library already has
#    (gemm_add/sub, gemm_nt, syrk, chol, trsm, trsmrt, lu, trsm_lu, trsm_ru) need not be written.
# ============================================================================================================
def k_tril(shapes):
    # A kernel constructor receives the concrete SHAPES of its arrays, [(rows, cols)] in argument order, because
    # the compiler instantiates it once per tile shape it meets (tiles are rectangles in general).
    # Kernel(name, arrays, dims)
    #   name   : the op name plus the shape (names must be unique per instance)
    #   arrays : {"C": 2} -> one array called C with 2 indices.  The ORDER of this dict is the argument order of
    #            the emitted function and must match the op's [outputs + inputs].
    #   dims   : symbolic sizes used in loop bounds; here only b (C is square here: a diagonal tile)
    b = shapes[0][0]
    K = TG.Kernel(f"tril_{b}", {"C": 2}, {"b": b})
    C = K.A("C")                                 # accessor: C("i", "j") is the element C[i][j]
    with K.loop("i", 0, "b"):                    # for i in [0, b)
        with K.loop("j", "i+1", "b"):            # for j in [i+1, b)   -- bounds may be affine in outer loop variables
            K.assign(C("i", "j"), 0.0)           # C[i][j] = 0        -- the compiler turns this into one @fmovs per row
    return K

TG.LIBRARY["tril"] = k_tril                      # register it under the op name so the compiler can find it


# ============================================================================================================
# 3. TEST DATA and the REFERENCE ANSWER (numpy).  The compiler cannot know what "correct" means for a new
#    algorithm, so you provide the inputs and the expected outputs; they become initial_store.json and
#    expected_store.json in the package, and run.py compares against them on the machine.
#    data(sizes, tile) -> (inputs, expected)
#       inputs   : {matrix name: array of the shape implied by `axes`}  -- tile ("A", i, j) is the (i, j) bn x bk tile
#       expected : {matrix name: array}   -- the final value of every tile of that matrix that a PE owns
# ============================================================================================================
def syrk_data(sizes, tile):
    rng = np.random.default_rng(0); n, k = sizes["n"], sizes["k"]
    A = rng.standard_normal((n, k)).astype(np.float32)
    C0 = rng.standard_normal((n, n)).astype(np.float32)            # initial C
    Cref = np.tril(C0.astype(np.float64) - A.astype(np.float64) @ A.astype(np.float64).T).astype(np.float32)
    return {"A": A, "C": C0}, {"C": Cref}


# ============================================================================================================
# COMPILE.  autogen.compile(...) does, in order:
#   for every tile length per axis in (4, 8, 16, 32) and placement in (cyclic, blocked):  -- the mapping-layer search
#       build the equations for those tile counts, schedule them on the h x w grid, attach the tile kernels,
#       price the schedule (tile kernels by tilegen's cost model, communication by the DAG model)
#   take the cheapest, lower it to fabric routes and per-PE programs, write the package to `out`,
#   fill initial/expected stores from data(n, b), and run the package in the numpy executor.
# Parameters you set here:
#   sizes      the axes of the problem and their lengths;   axes   which axes each matrix runs along
#   h, w       PE grid;   tiles  the kernel names the equations use;
#   arch       "wse3-hw" (CS-3 dialect) or "wse3-sim-1.4" (simulator dialect)
# ============================================================================================================
if __name__ == "__main__":
    sizes = {"n": 64, "k": 32}                       # C is n x n, A is n x k
    axes = {"A": ("n", "k"), "C": ("n", "n")}        # rows/cols of each matrix run along these axes
    h, w = 8, 8
    best, out, err = autogen.compile(
        syrk_equations, sizes, axes, h, w,
        tiles=["gemm_nt", "syrk", "tril"],
        data=syrk_data,
        out=os.path.join(ROOT, "experiments", "examples", f"syrk_{h}x{w}_{sizes['n']}x{sizes['k']}"),
        arch="wse3-hw")
    print(f"\nchosen tile lengths {best['tile']} (tiles of C: {best['shapes']['C']}, of A: {best['shapes']['A']}), placement={best['placement']}")
    print(f"instruction-level check (numpy executor running the emitted programs): max abs err {err:.2e}")
    print(f"next: copy {out} to a machine with the Cerebras SDK and run   bash build.sh   "
          f"(run.py prints the same max-abs-error and the cycle count)")
