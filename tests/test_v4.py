import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
import math
from schedule_v4 import *
from costmodel_v1 import HW as HW1, gemm_variant_cost


def show(title, results, top=5):
    print(title)
    for cost, name, c in results[:top]:
        print(f"   {cost:12.0f}  steps={c['steps']:3d} maxhop={c['maxhop']:2d} mem/PE={c['mem']:7.0f} "
              f"colors={c['colors']}  comm={c['comm']:10.0f} compute={c['compute']:10.0f}  {name}")


def main():
    hw = HW()

    # ---------------- E1: square group, do Cannon and MeshGEMM emerge? ----------------
    print("E1  square 8x8 group, GEMM 256^3: the family's best schedules")
    res = search(8, 8, 256, 256, 256, hw, Ks=[8, 16], batches=(1, 2, 4))
    show("   top-5:", res)
    best = res[0]
    print(f"   best = {best[1]}  (expected: K=8 batch=1 interleave on both axes = MeshGEMM)")
    # compare with the hand-written v1 formulas
    for name, params in (("cannon (identity)", (8, 1, 1, 1, "identity", "identity")),
                         ("meshgemm (interleave)", (8, 1, 1, 1, "interleave", "interleave"))):
        S = family(8, 8, *params)
        ok, _ = S.verify()
        c = S.cost(256, 256, 256, hw)
        v1 = gemm_variant_cost("cannon" if "cannon" in name else "meshgemm", 256, 256, 256, 8,
                               HW1(alpha=1.0, beta=1.0, gamma=0.5))[0]
        print(f"   {name:22s} verified={ok} v0.4 cost={c['cost']:10.0f}  v1 formula={v1:10.0f}  "
              f"maxhop={c['maxhop']} steps={c['steps']}")
    print()

    print("E1b 64x64 group, GEMM 512^3 (8x8-word tiles, latency-bound): identity vs interleave")
    for pr, pc in (("identity", "identity"), ("interleave", "interleave")):
        S = family(64, 64, 64, 1, 1, 1, pr, pc)
        ok, _ = S.verify(); c = S.cost(512, 512, 512, hw)
        print(f"   {pr:10s}/{pc:10s}: verified={ok} maxhop={c['maxhop']:2d} comm={c['comm']:8.0f} compute={c['compute']:8.0f} total={c['cost']:8.0f}")
    print()

    # ---------------- E2: non-square groups vs the lcm scheme ----------------
    print("E2  non-square groups: best family schedule vs WaferLLM lcm scheme (GEMM m=k=n=512)")
    for (h, w) in ((16, 64), (8, 24), (12, 18), (24, 36)):
        cL = lcm_cost(h, w, 512, 512, 512, hw)
        res = search(h, w, 512, 512, 512, hw, Ks=sorted({w, h, math.lcm(h, w)}), batches=(1, 2))
        if res:
            cb, nb, c = res[0]
            print(f"   {h:2d}x{w:<2d}: lcm scheme N={math.lcm(h,w):3d} steps={cL['steps']:3d} mem={cL['mem']:6.0f} cost={cL['cost']:10.0f} | "
                  f"search best steps={c['steps']:3d} mem={c['mem']:6.0f} cost={cb:10.0f}  ratio={cL['cost']/cb:5.2f}  [{nb}]")
        else:
            print(f"   {h:2d}x{w:<2d}: lcm scheme steps={cL['steps']:3d} cost={cL['cost']:10.0f} | search: no valid member")
    print()

    # ---------------- E3: batching in the latency-bound regime ----------------
    print("E3  latency-bound regime (tiny tiles): batch c shifts per step, 32x32 group")
    for (m, k, n) in ((256, 256, 256), (1024, 1024, 1024)):
        print(f"   GEMM {m}x{k}x{n}:")
        for batch in (1, 2, 4, 8):
            S = family(32, 32, 32, 1, 1, batch, "interleave", "interleave")
            ok, why = S.verify()
            c = S.cost(m, k, n, hw)
            print(f"      batch={batch}: verified={ok} steps={c['steps']:2d} maxhop={c['maxhop']:2d} "
                  f"mem/PE={c['mem']:6.0f} ({'ok' if c['mem_ok'] else 'OVER'})  comm={c['comm']:8.0f} "
                  f"compute={c['compute']:8.0f} total={c['cost']:8.0f}")


if __name__ == "__main__":
    main()
