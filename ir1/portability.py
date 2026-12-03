import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
Portability of the mapping IR: same representation, same search, different resource module.

WSE module  : 1 cycle/hop, multicast flooding, single ramp port, T_R=2 (stage 5 cycles),
              12,000 words/PE, 24 colors, gamma=1.5 cycles/flop.
Cluster module (a generic MPI cluster, in cycles of a 2 GHz node):
              no distance (alpha_hop = 0), per-message latency alpha_msg = 1 us = 2000 cycles,
              bandwidth 25 GB/s = 3 words/cycle (link = 0.33 cycles/word), no hardware multicast
              (broadcast = log2(P) messages, pipelined), allgather/reduce-scatter = ring,
              node compute 1 TFLOP/s = 500 flop/cycle (gamma = 0.002), memory 64 GB = 1.6e10
              words, colors unlimited.
If the IR is portable, the search must recover on the cluster module the choices that the
cluster literature made by hand:
   R1  Elemental's redundant inverse of the diagonal block (large alpha favours fewer, bigger messages)
   R2  COSMA's cubic 3D decomposition (memory never binds -> a = (W/p)^(1/3), c = p^(1/3) layers)
   R3  log-depth reduction trees beat chains (chain depth P costs P alpha_msg)
   R4  placement is irrelevant (Cannon == MeshGEMM) and non-square groups are fine
"""
import math, contextlib
import collectives as C
import schedule_v4 as S4
import dist_egraph as DE
from lower_bounds import bound, W_gemm


@contextlib.contextmanager
def cluster_module(alpha_msg=2000.0, link=1 / 3, gamma=0.002, mem=int(1.6e10)):
    saved = {k: getattr(C, k) for k in ("STAGE", "TR", "broadcast_line", "allgather_line", "reduce_line",
                                        "reduce_scatter_line", "transpose_grid", "transpose_grid_rect", "chain", "tree",
                                        "two_phase", "star", "auto_gen", "auto_gen_free_root")}
    saved_s4 = {k: getattr(S4, k) for k in ("STAGE", "TR", "COLOR_BUDGET")}
    a, b = alpha_msg, link

    def bcast(P, B):        return 0.0 if P == 1 else math.log2(P) * a + 2 * B * b          # pipelined tree
    def allgather(P, B):    return 0.0 if P == 1 else (P - 1) * a + (P - 1) * B * b          # ring
    def chain(P, B):        return (P - 1) * a + (P - 1) * B * b
    def tree(P, B):         return math.log2(P) * (a + B * b)
    def two_phase(P, B):    return 2 * math.sqrt(P) * (a + B * b)
    def star(P, B):         return (P - 1) * a + (P - 1) * B * b
    def rabenseifner(P, B): return (P - 1) * a + 2 * (P - 1) / P * B * b                     # reduce-scatter + gather
    def reduce_line(P, B):  return 0.0 if P == 1 else min(chain(P, B), tree(P, B), two_phase(P, B), rabenseifner(P, B))
    def rs(P, Btot):        return 0.0 if P == 1 else (P - 1) * a + (P - 1) / P * Btot * b
    def transpose(N, B):    return a + B * b
    def transpose_rect(h, w, B): return a + B * b
    C.STAGE, C.TR = a, 0.0
    C.broadcast_line, C.allgather_line, C.reduce_line, C.reduce_scatter_line = bcast, allgather, reduce_line, rs
    C.transpose_grid, C.transpose_grid_rect = transpose, transpose_rect
    C.chain, C.tree, C.two_phase, C.star = chain, tree, two_phase, star
    C.auto_gen = lambda P, B, max_depth=None: reduce_line(P, B)
    C.auto_gen_free_root = lambda P, B: reduce_line(P, B)
    S4.STAGE, S4.TR, S4.COLOR_BUDGET = a, 0.0, 10 ** 9
    try:
        yield dict(alpha=0.0, beta=b, gamma=gamma, mem=mem)
    finally:
        for k, v in saved.items(): setattr(C, k, v)
        for k, v in saved_s4.items(): setattr(S4, k, v)


def hw_s4(hw):
    return S4.HW(alpha=hw["alpha"], link=hw["beta"], gamma=hw["gamma"], mem=hw["mem"])


def ops_in(term):
    out = []
    def go(t):
        if t[0] not in ("D", "redist"): out.append(t[0])
        for c in t[1:]:
            if isinstance(c, tuple): go(c)
    go(term); return out


def r1_redundant_inverse(hw):
    print("R1  TRSM diagonal step: is Elemental's redundant inverse (linv_rep) chosen on the cluster?")
    for N, R in ((64, 8192), (256, 8192), (1024, 8192)):
        shapes = {"L11": (N, N), "B1": (N, R)}
        E = DE.EG(*DE.saturate(DE.dtrsm(DE.D("L11"), DE.D("B1"))), shapes)
        row = []
        for (h, w) in ((8, 8), (16, 16)):
            g = DE.Group(h, w, **hw)
            try:
                cost, term, _, _ = DE.extract(E, g)
                ks = sorted(set(o for o in ops_in(term) if o.startswith("l")))
                row.append(f"{h}x{w}: {','.join(ks)}")
            except RuntimeError:
                row.append(f"{h}x{w}: infeasible")
        print(f"     N={N:5d} R={R}:  " + "   ".join(row))


def r2_cosma_cubic(hw):
    print("R2  GEMM decomposition on p nodes: COSMA predicts a cubic domain, c = p^(1/3) layers")
    for (m, k, n, h, w) in ((16384, 16384, 16384, 8, 8), (32768, 32768, 32768, 16, 16), (65536, 65536, 65536, 32, 32)):
        p = h * w
        hwobj = hw_s4(hw)
        base = S4.analytic_circulation_cost(h, w, w, 1, 1, 1, 1, "identity", "identity", m, k, n, hwobj)
        best = None
        resident = (m * k + k * n) / p                      # inputs start in a 2D [MC,MR] layout
        for c_r in (1, 2, 4, 8):
            for c_c in (1, 2, 4, 8):
                for inl in ("local", "circ"):
                    for layout in ("blocked", "interleaved"):
                        r = S4.analytic_3d_cost(h, w, c_r, c_c, inl, m, k, n, hwobj, layout=layout)
                        if r["cost"] < math.inf and r["mem_ok"] and r["colors_ok"]:
                            # cost of moving the inputs from the 2D layout into the layered layout
                            # (allgathers at link cost + a few messages) -- the deferred initial-layout term
                            h_l, w_l = r["layer"]; c = c_r * c_c; k_l = k / c
                            if inl == "local":
                                need = (m / h_l) * k_l + k_l * (n / w_l)
                            else:
                                need = (m / h_l) * (k_l / w_l) + (k_l / w_l) * (n / w_l)
                            extra_words = max(0.0, need - resident)
                            r = dict(r); r["cost"] += extra_words * hw["beta"] + 2 * C.STAGE
                            r["comm_words"] += extra_words
                            if best is None or r["cost"] < best[1]["cost"]:
                                best = ((c_r * c_c, inl, layout), r)
        cosma_c = round(p ** (1 / 3))
        lb = bound(W_gemm(m, k, n), p, hw["mem"])
        (c, inl, layout), r = best
        print(f"     {m}^3 on {p:4d} nodes: COSMA c={cosma_c:2d} | search: c={c:2d} {inl:5s} ({layout})  "
              f"time vs 2D Cannon {base['cost']/r['cost']:.2f}x  I/O {r['comm_words']:.3g} vs bound {lb:.3g} (x{r['comm_words']/lb:.2f})")


def r3_reduce_trees(hw):
    print("R3  reduce of B words over P nodes: best pattern (cluster) vs best pattern (WSE)")
    for P in (16, 64, 256):
        for B in (16, 1024, 65536):
            cands = {"chain": C.chain(P, B), "tree": C.tree(P, B), "two_phase": C.two_phase(P, B)}
            best = min(cands, key=cands.get)
            print(f"     P={P:3d} B={B:6d}: cluster -> {best:10s}", end="")
            yield P, B, best


def r4_placement(hw):
    print("R4  placement and group shape on the cluster")
    hwobj = hw_s4(hw)
    m = k = n = 16384
    ca = S4.analytic_circulation_cost(16, 16, 16, 1, 1, 1, 1, "identity", "identity", m, k, n, hwobj)
    cm = S4.analytic_circulation_cost(16, 16, 16, 1, 1, 1, 1, "interleave", "interleave", m, k, n, hwobj)
    ns = S4.analytic_circulation_cost(24, 40, 40, 1, 1, 1, 1, "identity", "identity", m, k, n, hwobj)
    lcm = S4.analytic_lcm_cost(24, 40, m, k, n, hwobj, place="identity")
    print(f"     Cannon {ca['cost']:.4g}  MeshGEMM {cm['cost']:.4g}  -> ratio {cm['cost']/ca['cost']:.3f} (placement irrelevant: 1.000)")
    print(f"     non-square 24x40: K=w family {ns['cost']:.4g} vs lcm scheme {lcm['cost']:.4g} -> {lcm['cost']/ns['cost']:.2f}x (steps {ns['steps']} vs {lcm['steps']})")


if __name__ == "__main__":
    print("=== cluster resource module ===")
    with cluster_module() as hw:
        r1_redundant_inverse(hw)
        print()
        r2_cosma_cubic(hw)
        print()
        cluster_best = list(r3_reduce_trees(hw))
        print()
        r4_placement(hw)
    print("\n=== same questions under the WSE module (for contrast) ===")
    hw = dict(alpha=1.0, beta=1.0, gamma=1.5, mem=12000)
    r1_redundant_inverse(hw)
    print()
    print("R3  reduce: best pattern on the WSE")
    for (P, B, cb) in cluster_best:
        cands = {"chain": C.chain(P, B), "tree": C.tree(P, B), "two_phase": C.two_phase(P, B)}
        print(f"     P={P:3d} B={B:6d}: cluster -> {cb:10s}  WSE -> {min(cands, key=cands.get)}")
