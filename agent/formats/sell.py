"""
SELL-C (sliced ELLPACK, C = 4 rows per slice, sigma = 1: no row sorting) as a driver-format submission.

Why: ELL pads every row to the tile's longest row; SELL-C pads only to the longest row of each C-row slice, so a
power-law tile with one long row pays the padding on 4 rows instead of all of them.  The slice is stored
column-major (entry t of all C rows adjacent), which is the layout that lets a SIMD machine process a slice as a
vector; on a WSE PE there is no indexed-gather DSD, so here the loop is scalar and the win is only the padding --
a thing the harness's cost stage and then the hardware queue decide, not this file.

Packed layout (all f32, integers exact):
    [nrows, nslices, slen[0..nslices), base[0..nslices), col[...], val[...]]
    slice s holds rows s*C .. s*C+C (the last slice may be short: rows beyond nrows are padding with v = 0),
    its entries are at col/val[base[s] + t*C + i] for t in 0..slen[s), i in 0..C  (column-major in the slice).
The nonzero index k is the global position base[s] + t*C + i; rows beyond nrows are NOT iterated, and padding
entries inside a real row are iterated with v = 0 (they count in `stored`).
"""
import numpy as np
from kernelgen import DriverFormat

C = 4


class SellFormat(DriverFormat):
    name = "sell4"

    def pack(self, tile):
        nr, nc = tile.shape; ns = (nr + C - 1) // C
        rows_nz = [np.nonzero(tile[r])[0] for r in range(nr)]
        slen = [max([len(rows_nz[r]) for r in range(s * C, min(nr, s * C + C))] + [0]) for s in range(ns)]
        base = np.concatenate([[0], np.cumsum([L * C for L in slen])])[:-1]
        total = int(sum(L * C for L in slen))
        col = np.zeros(total, np.int64); val = np.zeros(total, np.float32)
        for s in range(ns):
            for i in range(C):
                r = s * C + i
                if r >= nr: continue
                cs = rows_nz[r]
                for t in range(slen[s]):
                    p = base[s] + t * C + i
                    if t < len(cs): col[p] = cs[t]; val[p] = tile[r, cs[t]]
        return np.concatenate([[nr, ns], slen, base, col, val]).astype(np.float32)

    def csl_header(self, d):
        return [f"    const nrows: i16 = @as(i16, store[{d}]); const ns: i16 = @as(i16, store[{d} + 1]);",
                f"    const slen: i16 = {d} + 2; const sbase: i16 = slen + ns;",
                "    var total: i16 = 0; var q: i16 = 0;",
                f"    while (q < ns) : (q += 1) {{ total += @as(i16, store[slen + q]) * {C}; }}",
                "    const ci: i16 = sbase + ns; const va: i16 = ci + total;"]

    def csl_loop(self, body):
        return (["    var s: i16 = 0;", "    while (s < ns) : (s += 1) {",
                 "        const L: i16 = @as(i16, store[slen + s]); const b: i16 = @as(i16, store[sbase + s]);",
                 "        var i: i16 = 0;",
                 f"        while (i < {C}) : (i += 1) {{",
                 f"            const r: i16 = s * {C} + i;",
                 "            if (r < nrows) {",
                 "                var t: i16 = 0;",
                 "                while (t < L) : (t += 1) {",
                 f"                    const k: i16 = b + t * {C} + i;",
                 "                    const c: i16 = @as(i16, store[ci + k]); const v: f32 = store[va + k];"]
                + ["                    " + x for x in body]
                + ["                }", "            }", "        }", "    }"])

    def py_iter(self, s, d):
        nr = int(s[d]); ns = int(s[d + 1]); slen = d + 2; sbase = slen + ns
        total = sum(int(s[slen + q]) * C for q in range(ns)); ci = sbase + ns; va = ci + total
        for q in range(ns):
            L = int(s[slen + q]); b = int(s[sbase + q])
            for i in range(C):
                r = q * C + i
                if r >= nr: continue
                for t in range(L):
                    k = b + t * C + i
                    yield r, int(s[ci + k]), float(s[va + k]), k

    # cost: like ELL (regular loops, padded entries cost a full iteration) but with the slice-local padding
    def per_nnz(self):
        import sparse as SP; return SP.SPMV_CYC_PER_NZ
    def per_row(self):
        import sparse as SP; return SP.SPMV_ROW
    def stored(self, st):
        # tile_stats has only the longest row (L) and the padding ratio of full ELL; the slice padding needs the
        # row lengths, which we do not have here -> estimate: half of ELL's padding (the harness cost stage shows
        # the exact packed size)
        return st["nnz"] + 0.5 * (st["rows"] * st["L"] - st["nnz"])
