import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, "..", ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""Certificate-driven branch and bound over the mapping space.

The search tree assigns the parameters of a schedule family one at a time (family, layers c_r, c_c,
in-layer kind, layout, ...).  Every partial assignment has a LOWER BOUND on the final cost that is
valid for every completion:
   LB(partial) = compute_lb + comm_lb(partial) + steps_lb(partial) * step_overhead
 - compute_lb : flops / p * gamma_min   (gamma_min = the smallest tile-gamma any completion can reach)
 - comm_lb    : the Loomis-Whitney word bound (COSMA, lower_bounds.bound) -- the same certificate the
                final answer is reported against -- times link cost; tightened once the layers are
                fixed (c known -> the 3D family's own words formula is a lower bound for its completions)
 - steps_lb   : the fewest communication steps any completion of this node can have
A node is pruned when LB >= best cost found so far.  Because the bounds are provable, pruning never
discards the optimum: the result equals exhaustive search, and the search can STOP when best <= LB(root)
* (1 + tolerance) -- the certificate doubles as a termination test.  Nothing in Tensify/Ansor-style
searches has this: they have no lower bound, so every pruning is a heuristic."""
import math, sys, itertools, time
sys.path.insert(0, _ROOT)
import schedule_v4 as S4
from lower_bounds import bound, W_gemm

HW = S4.HW(tile_gamma=True, step_overhead=700)
GAMMA_MIN = 1 / 1.141            # tile-gamma lower limit (1/rate)


def evaluate(cfg, m, k, n, h, w):
    """model cost INCLUDING the initial distribution of the inputs from a 2D layout (the term the earlier
    3D model omitted; without it the model undercuts the word certificate and no bound can be valid)"""
    fam, c_r, c_c, inl, layout = cfg
    p = h * w
    if fam == "2d":
        r = S4.analytic_circulation_cost(h, w, max(h, w), 1, 1, 1, 1, "interleave", "interleave", m, k, n, HW)
        return r["cost"]
    try:
        r = S4.analytic_3d_cost(h, w, c_r, c_c, inl, m, k, n, HW, layout=layout)
    except Exception:
        return math.inf
    if r["cost"] == math.inf or not r.get("mem_ok", True) or not r.get("colors_ok", True):
        return math.inf
    c = c_r * c_c; h_l, w_l = h // c_r, w // c_c; k_l = k / c
    resident = (m * k + k * n) / p
    need = (m / h_l) * k_l + k_l * (n / w_l) if inl == "local" else (m / h_l) * (k_l / w_l) + (k_l / w_l) * (n / w_l)
    return r["cost"] + max(0.0, need - resident) * HW.link


def lower_bound(partial, m, k, n, h, w, root_words_lb):
    """partial: dict with any subset of fam, c_r, c_c, inl, layout"""
    p = h * w
    compute = 2 * m * k * n / p * GAMMA_MIN
    words = root_words_lb
    steps = 1
    if "fam" in partial and partial["fam"] == "2d":
        steps = max(h, w)                                  # a 2D circulation has K steps
        words = max(words, (m / h) * k + k * (n / w) - (m * k + k * n) / p)   # each PE sees its A row-slab and B col-slab
    elif "c_r" in partial and "c_c" in partial:
        c = partial["c_r"] * partial["c_c"]; h_l, w_l = h // partial["c_r"], w // partial["c_c"]; k_l = k / c
        # the 3D family moves at least the in-layer inputs plus the cross-layer reduce of C
        inl_words = (m / h_l) * k_l + k_l * (n / w_l) if partial.get("inl", "local") == "local" else 0.0
        words = max(words, inl_words + (m / h_l) * (n / w_l) * (1 - 1 / c))
        steps = 1 if partial.get("inl") == "local" else (max(h_l, w_l) if "inl" in partial else 1)
    return compute + words * HW.link + steps * HW.step_overhead


def exhaustive(m, k, n, h, w):
    best, cnt = (math.inf, None), 0
    for cfg in configs(h, w):
        cnt += 1
        c = evaluate(cfg, m, k, n, h, w)
        if c < best[0]: best = (c, cfg)
    return best, cnt


def configs(h, w):
    yield ("2d", 1, 1, None, None)
    for c_r in (1, 2, 4, 8):
        for c_c in (1, 2, 4, 8):
            if c_r * c_c == 1: continue
            for inl in ("local", "circ"):
                for layout in ("blocked", "interleaved"):
                    yield ("3d", c_r, c_c, inl, layout)


def bnb(m, k, n, h, w, tol=0.0):
    p = h * w
    root_lb_words = bound(W_gemm(m, k, n), p, HW.mem)
    best = [math.inf, None]; evaluated = [0]; pruned = [0]
    # order: layers first (they fix the bound most), then in-layer kind, then layout
    def rec(partial, remaining):
        lb = lower_bound(partial, m, k, n, h, w, root_lb_words)
        if lb >= best[0]:
            pruned[0] += 1; return
        if not remaining:
            cfg = (partial["fam"], partial.get("c_r", 1), partial.get("c_c", 1), partial.get("inl"), partial.get("layout"))
            evaluated[0] += 1
            c = evaluate(cfg, m, k, n, h, w)
            if c < best[0]: best[0], best[1] = c, cfg
            return
        key, choices = remaining[0]
        for v in choices:
            if key == "c_c" and partial.get("c_r", 1) * v == 1 and partial["fam"] == "3d": continue
            rec({**partial, key: v}, remaining[1:])
    rec({"fam": "2d"}, [])
    rec({"fam": "3d"}, [("c_r", (1, 2, 4, 8)), ("c_c", (1, 2, 4, 8)), ("inl", ("local", "circ")), ("layout", ("blocked", "interleaved"))])
    root_lb = lower_bound({}, m, k, n, h, w, root_lb_words)
    return best, evaluated[0], pruned[0], root_lb


if __name__ == "__main__":
    print(f"{'problem':>18s} {'exhaustive':>11s} {'B&B evals':>10s} {'pruned':>7s} {'same optimum':>13s} {'best/LB(root)':>14s}  best config")
    for (m, h) in ((1024, 128), (2048, 256), (4096, 512), (4096, 720), (16384, 720)):
        t0 = time.time(); (be, cfg_e), n_e = exhaustive(m, m, m, h, h); te = time.time() - t0
        t0 = time.time(); (bb, cfg_b), n_b, pruned, lb = bnb(m, m, m, h, h); tb = time.time() - t0
        print(f"{m}^3/{h}^2 {n_e:>11d} {n_b:>10d} {pruned:>7d} {str(abs(be - bb) < 1e-6):>13s} {bb / lb:>14.2f}  {cfg_b}   [{te:.1f}s vs {tb:.1f}s]")
