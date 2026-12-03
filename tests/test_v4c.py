import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
from schedule_v4 import *
hw = HW()
print("E3  c-fold replication on a 32x32 group (tiny tiles -> latency-bound), placements: identity / interleave / stride-interleave")
for (m, k, n) in ((256, 256, 256), (512, 512, 512)):
    print(f"   GEMM {m}x{k}x{n}:")
    for c in (1, 2, 4):
        for place in ("identity", "interleave", "stride"):
            if c == 1 and place == "stride": continue
            S = replicated_family(32, 32, 32, c, place)
            ok, why = S.verify(); r = S.cost(m, k, n, hw)
            print(f"      c={c} {place:10s}: verified={ok} steps={r['steps']:2d} maxhop={r['maxhop']:2d} "
                  f"mem/PE={r['mem']:6.0f} ({'ok' if r['mem_ok'] else 'OVER'}) comm={r['comm']:8.0f} compute={r['compute']:8.0f} total={r['cost']:8.0f}")
