# API notes (exact; derived from blockdag.py and tilegen.py)

## BlockDAG  (`from blockdag import BlockDAG`)
```python
g = BlockDAG("name")
g.input(('A', i, j), ...)                 # blocks present before the first op (initial data)
g.op("opname", [in blocks], [out blocks], flops=<float>)   # one block-level statement, in program order
```
- An op's kernel receives arrays in the order: `outs + [x for x in ins if x not in outs]`.
- Dependencies are inferred from statement order: read-after-write (last writer), write-after-write,
  write-after-read (in-place updates).  A block version is multicast to every consumer by the compiler.
- `flops` is only used as a tie-breaker weight; put the true flop count.

## tilegen kernel IR  (`from tilegen import Kernel, sqrt`)
```python
K = Kernel("gemm_b8", {"C": 2, "A": 2, "B": 2}, {"b": 8})   # name, {array: ndim}, {dim name: size}
C, A, B = K.A("C"), K.A("A"), K.A("B")                      # accessors: C("i", "j"), C("i", 0), C("i+1", "j-1")
with K.loop("i", 0, "b"):                                   # bounds: int or affine string in dims / outer loop vars
    with K.loop("j", "i+1", "b"):                           #   ("k+1", "b-1", "2*i" are fine; "i*j", "b/2" are not)
        K.assign(C("i", "j"), C("i", "j") - A("i", "k") * B("k", "j"))
```
- Expressions: `+ - * /` between accesses, python floats, and `sqrt(x)`.  Arrays must be declared in the Kernel.
- The constructor signature is `ctor(shapes)` with `shapes = [(rows, cols)] per array, kernel argument order`;
  derive the dims from shapes (`b = shapes[0][0]`), never hard-code them.
- Array names and dim names: single tokens; loop variables must not collide with dim names.

### What vectorises (one DSD builtin per statement, the loop disappears)
A loop is vectorised when EVERY statement in it vectorises along the loop variable `v`:
- the target index depends on `v` with coefficient +1/-1 (a reduction into a scalar target does NOT vectorise);
- every index coefficient of `v` is 0, +1 or -1;
- reads of the target's own array are either the same element (in-place) or provably never the written element
  (e.g. `L("i","k")` read while writing `L("i","j")` under `j > k`);  a shifted read of the same array along `v`
  (`A[i] = A[i+1]`) is loop-carried and stays scalar;
- the statement has one of these shapes (X, Y vector along v; s scalar / constant / expression not depending on v):
    `T = X + Y`, `T = X - Y`         (fadds / fsubs)      `T = X + s`, `T = X - s`
    `T = T + s*X`, `T = T - X*s`     (fmacs, in place)    `T = X * s`  (fmuls)   `T = X / s`  (fdivs)
    `T = X`, `T = s`, `T = 1.5`      (fmovs)
  `T = X * Y` (elementwise product of two vectors) and `T = sqrt(X)` are NOT builtin shapes -> scalar loop.
  In `+`/`-` with a scalar, write the vector FIRST (`X + s`, not `s + X`); `s - X` is not a shape.
- A loop whose single child is a single-statement loop that vectorises along the OUTER variable is interchanged
  automatically (the inner loop stays scalar, the vector runs along the outer variable).
- Vectors with a loop-variable-dependent length (triangular loops) are supported (`@set_dsd_length`).
- Scalar statements cost ~10x a vector element each; a kernel with every statement scalar is accepted but slow.
  The harness reports per kernel: vector / scalar / interchanged counts and model cycles.

### Stream operands (advanced, optional)
`Kernel(..., streams={"n": "in"})` declares an input array that arrives from the fabric instead of memory.  A stream
array must be read by exactly ONE vector statement, not under any extra loop, walking it in row-major order once.
Only use this for halo-style inputs that are consumed once; the harness decides per op whether a stream is legal.

## reference(n, b) -> (mats, want)
```python
mats = {"A": lambda i, j: A[i*b:(i+1)*b, j*b:(j+1)*b]}      # initial block of every INPUT array name
want = lambda blk: ...float32 (b,b) array or None...        # expected FINAL content of an output block, None = unchecked
```
- Compute the answer in float64 with numpy/scipy (`np.linalg.cholesky`, `np.linalg.solve`, `scipy.linalg.lu`, ...),
  then cast; the harness tolerance is 1e-3 by default on f32 blocks.  Use `np.random.default_rng(0)`.
- Make the problem well conditioned (add `n * I` to a diagonal, use SPD `G G^T + n I` for Cholesky).
- want() may check in-place-updated input blocks too (e.g. the packed LU in the diagonal `A` blocks).

## KERNEL_TESTS = {op: fn(b) -> (arrays, expected)}
`arrays`: {array name: float32 ndarray} in the kernel's argument order (outputs first, zeros if written from
scratch); `expected`: {array name: ndarray} after running the kernel once.
