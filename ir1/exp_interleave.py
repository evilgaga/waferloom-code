import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""
Can search rediscover MeshGEMM's INTERLEAVE?

Setting (1D, one axis of the compute-shift GEMM): N logical ring positions 0..N-1; in
each step every position i sends its tile to position i+1 mod N.  A placement pi maps
ring position -> physical PE on a line 0..N-1.  Per step, the message from i travels
|pi(i+1) - pi(i)| hops through intermediate routers (static pass-through routes).

Metrics per step (spatial model of Luczynski et al.):
    latency   L = max_i |pi(i+1) - pi(i)|        (Cannon: N-1 wrap-around; MeshGEMM: 2)
    energy    E = sum_i |pi(i+1) - pi(i)|        (lower bound 2(N-1): a Hamiltonian cycle on
                                                  a line must cross every link twice)
    link load M = max over links AND directions of #messages crossing (lower bound 1)
Search: exhaustive over all placements with pi(0)=0 (rotation symmetry), N = 3..9.
Then: is INTERLEAVE (WaferLLM Algorithm 1) among the optima?  Are there optima it misses?
"""
import itertools, math


def interleave_placement(N):
    """WaferLLM Alg.1 defines send/recv indices for each physical core; convert to a
    ring->physical placement: start at physical 0, follow send_index around the cycle."""
    def send_index(idx):
        if idx % 2 == 0:
            s = min(idx + 2, N - 1)
        else:
            s = max(idx - 2, 0)
        if idx == N - 1:
            if N % 2 == 1:
                s = N - 2
        return s
    # follow the cycle from physical 0
    order, cur = [], 0
    for _ in range(N):
        order.append(cur)
        cur = send_index(cur)
    return order        # order[r] = physical PE of ring position r


def metrics(pi):
    N = len(pi)
    hops = [abs(pi[(r + 1) % N] - pi[r]) for r in range(N)]
    # links are bidirectional (one word/cycle per direction): count load per direction
    load_r = [0] * (N - 1); load_l = [0] * (N - 1)
    for r in range(N):
        a, b = pi[r], pi[(r + 1) % N]
        if b > a:
            for link in range(a, b): load_r[link] += 1
        else:
            for link in range(b, a): load_l[link] += 1
    return max(hops), sum(hops), max(load_r + load_l)


def main():
    print(f"{'N':>2s} {'#placements':>11s} {'min maxhop':>10s} {'min energy':>10s} {'min load':>8s} "
          f"{'#optima (maxhop=2)':>19s} {'interleave':>22s} {'cannon(identity)':>18s}")
    for N in range(3, 10):
        best_L = best_E = best_M = math.inf
        optima = []
        count = 0
        for rest in itertools.permutations(range(1, N)):
            pi = (0,) + rest
            count += 1
            L, E, M = metrics(pi)
            best_L, best_E, best_M = min(best_L, L), min(best_E, E), min(best_M, M)
            optima.append((L, E, M, pi))
        two_hop = [o for o in optima if o[0] == 2]
        pareto = [o for o in two_hop if not any((p[1] <= o[1] and p[2] <= o[2] and (p[1], p[2]) != (o[1], o[2])) for p in two_hop)]
        il = tuple(interleave_placement(N))
        # normalise rotation so pi(0)=0 for comparison: rotate ring start
        il_rot = min((tuple(il[k:] + il[:k]) for k in range(N)), key=lambda t: t.index(0))
        k = il.index(0); il_norm = il[k:] + il[:k]
        Lil, Eil, Mil = metrics(il_norm)
        Lc, Ec, Mc = metrics(tuple(range(N)))
        print(f"{N:2d} {count:11d} {best_L:10d} {best_E:10d} {best_M:8d} {len(two_hop):19d} "
              f"L={Lil} E={Eil} M={Mil:<9d} L={Lc} E={Ec} M={Mc}")
        if N <= 7:
            print(f"      2-hop Pareto-optimal placements (ring pos -> PE):")
            for L, E, M, pi in sorted(pareto)[:6]:
                flag = "  <- INTERLEAVE" if tuple(pi) == tuple(il_norm) else ""
                print(f"         {pi}  energy={E} load={M}{flag}")
            print(f"      interleave placement: {il_norm}")
    print("\nlower bounds: maxhop >= 2 (a cycle on a line cannot keep all consecutive pairs adjacent),")
    print("energy >= 2(N-1) (every link crossed at least twice), directional load >= 1.")


if __name__ == "__main__":
    main()
