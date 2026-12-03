import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""initial/expected stores for a 3D-local output: PE (y,x) in layer (lr,lc) at in-layer position
(il,jl) holds A[il-th row block, k-slab l] and B[k-slab l, jl-th col block]; after the two
reduce-scatters it owns one chunk of the C tile (il, jl)."""
import sys, os, json
sys.path.insert(0, _HERE); sys.path.insert(0, _ROOT)
import numpy as np
from ir_point import IRPoint
from expand3d import expand_3d_local, layer_members
import schedule_v4 as S4

def make(h, w, c_r, c_c, layout, m, k, n, outdir):
    pt = IRPoint("3d", h, w, {"c_r": c_r, "c_c": c_c, "layout": layout, "m": m, "k": k, "n": n, "inlayer": "local"})
    ex = expand_3d_local(pt); info = layer_members(h, w, c_r, c_c, layout)
    bm, kl, bn = ex.tile; c = c_r * c_c
    rng = np.random.default_rng(0)
    A = rng.standard_normal((m, k)).astype(np.float32); B = rng.standard_normal((k, n)).astype(np.float32)
    Cref = A @ B
    smap = json.load(open(os.path.join(outdir, "store_map.json")))
    init, expect = {}, {}
    for key, mp in smap.items():
        y, x = map(int, key.split(",")); lr, lc, il, jl, rp, cp = info[(y, x)]
        l = lr * c_c + lc                                    # k-slab index of this layer
        words = max(off + ln for off, ln in mp.values()); arr = np.zeros(words, np.float32)
        a_off, _ = mp["A"]; b_off, _ = mp["B"]; c_off, c_len = mp["Cown"]
        arr[a_off:a_off + bm * kl] = A[il*bm:(il+1)*bm, l*kl:(l+1)*kl].ravel()
        arr[b_off:b_off + kl * bn] = B[l*kl:(l+1)*kl, jl*bn:(jl+1)*bn].ravel()
        init[key] = arr.tolist()
        tile = Cref[il*bm:(il+1)*bm, jl*bn:(jl+1)*bn].ravel()
        chunk_row = (bm * bn) // c_c; chunk_col = chunk_row // c_r
        own = tile[lc * chunk_row + lr * chunk_col: lc * chunk_row + (lr + 1) * chunk_col]
        assert len(own) == c_len, (len(own), c_len)
        expect[key] = {"Cown": [c_off, own.tolist()]}
    json.dump(init, open(os.path.join(outdir, "initial_store.json"), "w"))
    json.dump(expect, open(os.path.join(outdir, "expected_store.json"), "w"))
    hw = S4.HW(gamma=1.5); r = S4.analytic_3d_cost(h, w, c_r, c_c, "local", m, k, n, hw, layout=layout)
    json.dump({"predicted_cycles": r["cost"], "gamma": 1.5}, open(os.path.join(outdir, "model.json"), "w"))
    print(f"3D {layout} c={c}: initial/expected stores written; model {r['cost']:.0f} cycles; own chunk {c_len} words/PE")

if __name__ == "__main__":
    make(8, 8, 2, 2, "interleaved", 64, 64, 64, _HERE + "/out_3d_c4_interleaved")
