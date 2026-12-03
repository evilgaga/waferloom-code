"""
IR1 identities for the new classes (2026-11-24), written like R1-R15: equalities only, no named algorithms.

STENCIL (class B)    R16  jacobi(u) = c * (shift(u,N) + shift(u,S) + shift(u,W) + shift(u,E))   -- the directional split
                     R12  the four (or eight) directional terms are bracketed / ordered freely (associativity, commutativity)
                     R17  shift(shift(u,N),S) = u   (opposite shifts cancel: halo rows are exact copies, which is why a strip
                          sent one hop is the neighbour's shifted field)
                     members: accumulate N,S first then W,E (our localgen kernel), E,W first, or a 2-level split
                     (vertical sum + horizontal sum) -- all one e-class.

FFT (class D)        R18  dft(x, n) = dit( dft(even(x), n/2), dft(odd(x), n/2) )     decimation in time
                     R19  dft(x, n) = dif( dft(lo(x) + hi(x), n/2), dft((lo(x) - hi(x)) * tw(n), n/2) )   decimation in frequency
                     both recurse; the e-class of dft(x, n) holds every mixed DIT/DIF recursion tree -> the mapping layer
                     chooses which levels are cross-PE (dataflow.fft_1d exchanges) and which are local.

TRANSPOSE (class D)  R20  T(block(A11,A12,A21,A22)) = block(T(A11), T(A21), T(A12), T(A22))   recursive block transpose
                     R21  T(T(A)) = A
                     R22  T(mul(A, B)) = mul(T(B), T(A))     -- links transpose to GEMM: C = A^T B can be "transpose then
                          multiply" or "multiply with a transposed operand" (schedule_v4.analytic_transpose_then_gemm_cost
                          already prices the first; this rule makes the second a member of the same class).
"""
from __future__ import annotations
from egglog import *


class V(Expr):
    def __init__(self, name: StringLike) -> None: ...


# ---------------------------------------------------------------- stencil
@function
def shift(u: V, d: String) -> V: ...
@function
def add(a: V, b: V) -> V: ...
@function
def scale(a: V) -> V: ...          # the 1/4 (or any constant) factor
@function
def jacobi(u: V) -> V: ...


def stencil_rules():
    u, a, b, c = vars_("u a b c", V)
    return [
        rewrite(jacobi(u)).to(scale(add(add(shift(u, "N"), shift(u, "S")), add(shift(u, "W"), shift(u, "E"))))),   # R16
        rewrite(add(a, b)).to(add(b, a)),                                                                             # R12
        rewrite(add(add(a, b), c)).to(add(a, add(b, c))),
        rewrite(shift(shift(u, "N"), "S")).to(u), rewrite(shift(shift(u, "S"), "N")).to(u),                           # R17
        rewrite(shift(shift(u, "W"), "E")).to(u), rewrite(shift(shift(u, "E"), "W")).to(u),
    ]


# ---------------------------------------------------------------- fft
@function
def dft(x: V, n: i64) -> V: ...
@function
def even(x: V) -> V: ...
@function
def odd(x: V) -> V: ...
@function
def lo(x: V) -> V: ...
@function
def hi(x: V) -> V: ...
@function
def plus(a: V, b: V) -> V: ...
@function
def minus(a: V, b: V) -> V: ...
@function
def tw(x: V, n: i64) -> V: ...     # twiddle multiply for size n
@function
def dit(e: V, o: V) -> V: ...      # butterfly combine (DIT)
@function
def dif(l: V, h: V) -> V: ...      # interleave outputs (DIF)


def fft_rules():
    x = vars_("x", V)[0] if False else var("x", V)
    n = var("n", i64)
    return [
        rule(dft(x, n), n > 1).then(union(dft(x, n)).with_(dit(dft(even(x), n / 2), dft(odd(x), n / 2)))),                       # R18
        rule(dft(x, n), n > 1).then(union(dft(x, n)).with_(dif(dft(plus(lo(x), hi(x)), n / 2), dft(tw(minus(lo(x), hi(x)), n), n / 2)))),  # R19
    ]


# ---------------------------------------------------------------- transpose
@function
def T(a: V) -> V: ...
@function
def block(a: V, b: V, c: V, d: V) -> V: ...
@function
def mul(a: V, b: V) -> V: ...


def transpose_rules():
    a, b, c, d = vars_("a b c d", V)
    return [
        birewrite(T(block(a, b, c, d))).to(block(T(a), T(c), T(b), T(d))),   # R20
        rewrite(T(T(a))).to(a),                                               # R21 (the other direction would be unbounded)
        birewrite(T(mul(a, b))).to(mul(T(b), T(a))),                          # R22
        # R21 applied inside a product: a^T b = (b^T a)^T needs T(T(.)) to be introduced on demand
        rule(mul(T(a), b)).then(union(mul(T(a), b)).with_(T(mul(T(b), a)))),
    ]


def derivable(eg, lhs, rhs):
    try: eg.check(eq(lhs).to(rhs)); return True
    except Exception: return False


if __name__ == "__main__":
    # stencil: the kernel's accumulation order is a member; a 3-direction sum is not
    eg = EGraph()
    for r in stencil_rules(): eg.register(r)
    u = V("u"); root = eg.let("st", jacobi(u))
    eg.run(8)
    kernel_order = scale(add(add(add(shift(u, "N"), shift(u, "S")), shift(u, "E")), shift(u, "W")))   # localgen: vertical, then E, then W
    two_level = scale(add(add(shift(u, "W"), shift(u, "E")), add(shift(u, "N"), shift(u, "S"))))
    wrong = scale(add(add(shift(u, "N"), shift(u, "S")), shift(u, "E")))
    print("stencil : kernel order", derivable(eg, root, kernel_order), "| horizontal-first", derivable(eg, root, two_level), "| 3-direction sum rejected", not derivable(eg, root, wrong))
    cancel = eg.let("c2", shift(shift(u, "N"), "S")); eg.run(2)
    print("          shift N then S == u:", derivable(eg, cancel, u))
    # fft: DIT, DIF and a mixed tree are members of dft(x, 8)
    eg = EGraph()
    for r in fft_rules(): eg.register(r)
    x = V("x"); root = eg.let("f", dft(x, i64(8)))
    eg.run(6)
    dit3 = dit(dft(even(x), i64(4)), dft(odd(x), i64(4)))
    dif3 = dif(dft(plus(lo(x), hi(x)), i64(4)), dft(tw(minus(lo(x), hi(x)), i64(8)), i64(4)))
    mixed = dit(dif(dft(plus(lo(even(x)), hi(even(x))), i64(2)), dft(tw(minus(lo(even(x)), hi(even(x))), i64(4)), i64(2))), dft(odd(x), i64(4)))
    wrong = dit(dft(even(x), i64(4)), dft(even(x), i64(4)))
    print("fft     : DIT", derivable(eg, root, dit3), "| DIF", derivable(eg, root, dif3), "| mixed DIT(DIF, .)", derivable(eg, root, mixed), "| even/even rejected", not derivable(eg, root, wrong))
    # transpose: block recursion, involution, and the GEMM link
    eg = EGraph()
    for r in transpose_rules(): eg.register(r)
    A, B = V("A"), V("B")
    A11, A12, A21, A22 = V("A11"), V("A12"), V("A21"), V("A22")
    r1 = eg.let("t1", T(block(A11, A12, A21, A22))); r2 = eg.let("t2", T(mul(A, B))); r3 = eg.let("t3", T(T(mul(A, B))))
    eg.run(6)
    r4 = eg.let("t4", mul(T(A), B)); eg.run(4)
    print("transpose: block", derivable(eg, r1, block(T(A11), T(A21), T(A12), T(A22))), "| (AB)^T = B^T A^T", derivable(eg, r2, mul(T(B), T(A))),
          "| ((AB)^T)^T = AB", derivable(eg, r3, mul(A, B)), "| A^T B is also (B^T A)^T", derivable(eg, r4, T(mul(T(B), A))))
