"""Layer 0: local block-kernel generator for one PE.

An operand is a 2-D view of the PE's `store` array: Op(rows, cols, rs, cs) with base offset supplied at
run time (an i16 offset into `store`).  Transposes and sub-blocks are just different strides, so a single
generator covers GEMM-NN, GEMM-NT (C -= A B^T), SYRK-shaped updates, and the triangular solves.
Forms for the GEMM family, chosen by the PE-level cost model (pe_bench fits) and the target's constraints:
  rowfmacs  : for r, t: @fmacs(C_row_r, C_row_r, B_row_t, A[r,t])          bm*bk ops of length bn
              cost = bm*bk*(34.3 + bn/0.498)                                 [pe_bench v1, CS-3 == sim]
  dsrmap    : for t: 3 x @load_to_dsr, @map over A column t walking C rows   bk ops; the walk has no
              per-step issue cost: cost = bk*(42.2 + bm*bn/0.493)            [pe_bench_v2 v5, CS-3]
              requires the walked operand (C rows) to be consecutive in memory: rs == cols*cs
  outer     : per t: @fmuls(tmp2d, A[:,t] bcast, B[t,:] bcast); @fadds       2*bk ops of length bm*bn
              cost = 2*bk*(13.6 + bm*bn/1.141)                               [pe_bench v2, SIM ONLY:
              4 mem4d descriptors exceed the hardware DSR file (16)]
Triangular kernels: forward substitution over rows (TRSM-left) / columns (TRSM-right-transposed), each
row/column one @fmovs + j x @fmacs + one @fmuls; CHOL stays scalar (b^3/3 flops, small at b=8).
Every emitted kernel is a plain `fn name(off1: i16, off2: i16, off3: i16) void` over comptime block
dims, with file-scope `var` DSDs (hardware dominance rule) and one @increment_dsd_offset per statement."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Op:
    rows: int; cols: int; rs: int; cs: int          # element (r, c) at base + r*rs + c*cs
    @property
    def T(self): return Op(self.cols, self.rows, self.cs, self.rs)
    @property
    def row_consecutive(self): return self.rs == self.cols * self.cs

def rowmajor(rows, cols): return Op(rows, cols, cols, 1)

# ---------------------------------------------------------------------------- cost model (cycles)
def cost_rowfmacs(bm, bk, bn): return bm * bk * (34.3 + bn / 0.498)
def cost_dsrmap(bm, bk, bn):   return bk * (42.2 + bm * bn / 0.493)
def cost_outer(bm, bk, bn):    return 2 * bk * (13.6 + bm * bn / 1.141)

def choose_gemm_form(A: Op, B: Op, C: Op, target: str):
    bm, bk, bn = C.rows, A.cols, C.cols
    cands = {"rowfmacs": cost_rowfmacs(bm, bk, bn)}
    if C.row_consecutive:                       # the DSR walk needs consecutive C rows
        cands["dsrmap"] = cost_dsrmap(bm, bk, bn)
    if target != "wse3-hw":                     # mem4d outer product: simulator only (DSR file limit on hw)
        cands["outer"] = cost_outer(bm, bk, bn)
    best = min(cands, key=cands.get)
    return best, cands

# ---------------------------------------------------------------------------- DSD declarations
class Decls:
    """collects the file-scope DSDs the kernels need (deduplicated by (len, stride)).
    Emission style follows the target: the 2026-05 hardware backend needs `var` file-scope DSDs (SSA
    materialisation / dominance, F9) and inline increments; the 1.4.0 simulator runs `const` DSDs with
    const-bound increments ~18% faster (v8/v12 reports), and does not check dominance."""
    def __init__(self, style="var"): self.items = {}; self.kw = "var" if style == "var" else "const"; self.style = style
    def vec(self, length, stride, mem="store"):
        name = f"dsd_l{length}_s{stride}" + ("" if mem == "store" else f"_{mem}")
        self.items[name] = f"{self.kw} {name} = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{length}}} -> {mem}[i * {stride}] }});"
        return name
    def mem4d(self, name, r, c, expr):
        self.items[name] = f"{self.kw} {name} = @get_dsd(mem4d_dsd, .{{ .tensor_access = |r, c|{{{r}, {c}}} -> {expr} }});"
        return name
    def text(self): return "\n".join(self.items.values())
    @property
    def kw_local(self): return "var" if self.style == "var" else "const"

# ---------------------------------------------------------------------------- GEMM: C (+/-)= A * B
def gemm(name, A: Op, B: Op, C: Op, sign: int, target: str, d: Decls, form=None):
    """A: bm x bk, B: bk x bn, C: bm x bn (any strides).  sign +1 / -1."""
    bm, bk, bn = C.rows, A.cols, C.cols
    assert A.rows == bm and B.rows == bk and B.cols == bn
    form = form or choose_gemm_form(A, B, C, target)[0]
    s = "" if sign > 0 else "-"
    if form == "rowfmacs":
        Crow = d.vec(bn, C.cs); Brow = d.vec(bn, B.cs)
        return f'''fn {name}(C_off: i16, A_off: i16, B_off: i16) void {{
    var r: i16 = 0;
    while (r < {bm}) : (r += 1) {{
        var C_row = @increment_dsd_offset({Crow}, C_off + r * {C.rs}, f32);
        var t: i16 = 0;
        while (t < {bk}) : (t += 1) {{
            @fmacs(C_row, C_row, @increment_dsd_offset({Brow}, B_off + t * {B.rs}, f32), {s}store[A_off + r * {A.rs} + t * {A.cs}]);
        }}
    }}
}}''', form
    if form == "dsrmap":
        Crow = d.vec(bn, C.cs); Brow = d.vec(bn, B.cs); Acol = d.vec(bm, A.rs)
        step = f"fmac_step_{name}"
        return f'''fn {step}(a: f32) void {{ @fmacs(dsr_dest1, dsr_src0_1, dsr_src1_1, {s}a); }}
fn {name}(C_off: i16, A_off: i16, B_off: i16) void {{
    var t: i16 = 0;
    while (t < {bk}) : (t += 1) {{
        var C0 = @increment_dsd_offset({Crow}, C_off, f32);
        var Bt = @increment_dsd_offset({Brow}, B_off + t * {B.rs}, f32);
        var At = @increment_dsd_offset({Acol}, A_off + t * {A.cs}, f32);
        @load_to_dsr(dsr_dest1, C0, .{{ .save_address = true }});
        @load_to_dsr(dsr_src0_1, C0, .{{ .save_address = true }});
        @load_to_dsr(dsr_src1_1, Bt, .{{ .save_address = false }});
        @map({step}, At);
    }}
}}''', form
    if form == "outer":
        C2 = d.mem4d(f"m4_C_{name}", bm, bn, f"store[r * {C.rs} + c * {C.cs}]")
        T2 = d.mem4d(f"m4_T_{name}", bm, bn, f"tmp[r * {bn} + c]")
        Ab = d.mem4d(f"m4_A_{name}", bm, bn, f"store[r * {A.rs}]")          # A[:, t] broadcast along c
        Bb = d.mem4d(f"m4_B_{name}", bm, bn, f"store[c * {B.cs}]")          # B[t, :] broadcast along r
        acc = "@fadds" if sign > 0 else "@fsubs"
        kw = d.kw_local
        return f'''fn {name}(C_off: i16, A_off: i16, B_off: i16) void {{
    {kw} C2 = @increment_dsd_offset({C2}, C_off, f32);
    var t: i16 = 0;
    while (t < {bk}) : (t += 1) {{
        {kw} At = @increment_dsd_offset({Ab}, A_off + t * {A.cs}, f32);
        {kw} Bt = @increment_dsd_offset({Bb}, B_off + t * {B.rs}, f32);
        @fmuls({T2}, At, Bt);
        {acc}(C2, C2, {T2});
    }}
}}''', form
    raise ValueError(form)

# ---------------------------------------------------------------------------- triangular solves
def trsm_left(name, L: Op, Bm: Op, X: Op, d: Decls):
    """X = L^-1 B, L lower b x b, B/X b x n: row substitution (rows as vectors)"""
    b, n = X.rows, X.cols
    Xrow = d.vec(n, X.cs); Brow = d.vec(n, Bm.cs)
    return f'''fn {name}(X_off: i16, L_off: i16, B_off: i16) void {{
    var r: i16 = 0;
    while (r < {b}) : (r += 1) {{
        var X_row = @increment_dsd_offset({Xrow}, X_off + r * {X.rs}, f32);
        @fmovs(X_row, @increment_dsd_offset({Brow}, B_off + r * {Bm.rs}, f32));
        var j: i16 = 0;
        while (j < r) : (j += 1) {{
            @fmacs(X_row, X_row, @increment_dsd_offset({Xrow}, X_off + j * {X.rs}, f32), -store[L_off + r * {L.rs} + j * {L.cs}]);
        }}
        @fmuls(X_row, X_row, 1.0 / store[L_off + r * {L.rs} + r * {L.cs}]);
    }}
}}'''

def trsm_right_t(name, L: Op, Bm: Op, X: Op, d: Decls):
    """X = B L^-T, L lower b x b, B/X m x b: column substitution (columns as strided vectors)"""
    m, b = X.rows, X.cols
    Xcol = d.vec(m, X.rs); Bcol = d.vec(m, Bm.rs)
    return f'''fn {name}(X_off: i16, L_off: i16, B_off: i16) void {{
    var c: i16 = 0;
    while (c < {b}) : (c += 1) {{
        var X_col = @increment_dsd_offset({Xcol}, X_off + c * {X.cs}, f32);
        @fmovs(X_col, @increment_dsd_offset({Bcol}, B_off + c * {Bm.cs}, f32));
        var j: i16 = 0;
        while (j < c) : (j += 1) {{
            @fmacs(X_col, X_col, @increment_dsd_offset({Xcol}, X_off + j * {X.cs}, f32), -store[L_off + c * {L.rs} + j * {L.cs}]);
        }}
        @fmuls(X_col, X_col, 1.0 / store[L_off + c * {L.rs} + c * {L.cs}]);
    }}
}}'''

def chol(name, A: Op, L: Op):
    """scalar Cholesky of a b x b block (b^3/3 flops; vectorising the inner dot products is the next step)"""
    b = A.rows
    return f'''fn {name}(L_off: i16, A_off: i16) void {{
    var j: i16 = 0;
    while (j < {b}) : (j += 1) {{
        var s: f32 = store[A_off + j * {A.rs} + j * {A.cs}];
        var k: i16 = 0;
        while (k < j) : (k += 1) {{ s -= store[L_off + j * {L.rs} + k * {L.cs}] * store[L_off + j * {L.rs} + k * {L.cs}]; }}
        const ljj: f32 = math.sqrt_f32(s);
        store[L_off + j * {L.rs} + j * {L.cs}] = ljj;
        var i: i16 = j + 1;
        while (i < {b}) : (i += 1) {{
            var t: f32 = store[A_off + i * {A.rs} + j * {A.cs}];
            var k2: i16 = 0;
            while (k2 < j) : (k2 += 1) {{ t -= store[L_off + i * {L.rs} + k2 * {L.cs}] * store[L_off + j * {L.rs} + k2 * {L.cs}]; }}
            store[L_off + i * {L.rs} + j * {L.cs}] = t / ljj;
        }}
        var z: i16 = 0;
        while (z < j) : (z += 1) {{ store[L_off + z * {L.rs} + j * {L.cs}] = 0.0; }}
    }}
}}'''

DSR_DECLS = '''const dsr_dest1 = @get_dsr(dsr_dest, 1);
const dsr_src0_1 = @get_dsr(dsr_src0, 1);
const dsr_src1_1 = @get_dsr(dsr_src1, 1);'''

def matvec(name, MT, NT, d: Decls, target):
    """y[NT] += x[MT] . W[MT x NT] (row-major W): @map over x, the dest/src0 DSRs fixed on y, src1 walking W row
    by row (WaferLLM's MeshGEMV form).  MT ops-worth of fmacs of length NT with no per-step issue cost."""
    yv = d.vec(NT, 1); xv = d.vec(MT, 1); wv = d.vec(NT, 1)
    step = f"fmac_step_{name}"
    return f'''fn {step}(a: f32) void {{ @fmacs(dsr_dest1, dsr_src0_1, dsr_src1_1, a); }}
fn {name}(y_off: i16, x_off: i16, W_off: i16) void {{
    var Y = @increment_dsd_offset({yv}, y_off, f32);
    var X = @increment_dsd_offset({xv}, x_off, f32);
    var W0 = @increment_dsd_offset({wv}, W_off, f32);
    @load_to_dsr(dsr_dest1, Y, .{{ .save_address = false }});
    @load_to_dsr(dsr_src0_1, Y, .{{ .save_address = false }});
    @load_to_dsr(dsr_src1_1, W0, .{{ .save_address = true }});
    @map({step}, X);
}}'''

def csr_kernels(d: Decls):
    """sparse tile kernels (sparse.py).  A tile is PACKED in the f32 store, integers held exactly as f32:
         csr  [nrows, nnz, rowptr[nrows+1], col[nnz], val[nnz]]
         coo  [nnz, row[nnz], col[nnz], val[nnz]]
         ell  [nrows, L, col[nrows*L], val[nrows*L]]                 (rows padded to L with val 0, col 0)
         dia  [nrows, ncols, nd, off[nd], val[nd*nrows], scratch[nrows]]   (val[d*nrows + r] = A[r, r + off[d]])
       spmv_*: P[r] += sum val * x[col]   -- csr/coo/ell are scalar (one fma per stored entry: data-dependent loop
       bounds, the part tilegen cannot express); dia is VECTOR: per diagonal one elementwise @fmuls into scratch and
       one @fadds (the stationary-A / diagonal-streaming form of CereSpMM's BDIA).
       spmm_*: P[r, 0..N) += val * X[col, 0..N)  -- one @fmacs of length N per stored entry (dia: per (diag, row))."""
    return '''fn spmv_csr(p_off: i16, a_off: i16, x_off: i16) void {
    const nrows: i16 = @as(i16, store[a_off]);
    const nnz: i16 = @as(i16, store[a_off + 1]);
    const rp: i16 = a_off + 2; const ci: i16 = rp + nrows + 1; const va: i16 = ci + nnz;
    var r: i16 = 0;
    while (r < nrows) : (r += 1) {
        var k: i16 = @as(i16, store[rp + r]); const kend: i16 = @as(i16, store[rp + r + 1]);
        var acc: f32 = store[p_off + r];
        while (k < kend) : (k += 1) { acc += store[va + k] * store[x_off + @as(i16, store[ci + k])]; }
        store[p_off + r] = acc;
    }
}
fn spmm_csr(p_off: i16, a_off: i16, x_off: i16, N: i16) void {
    const nrows: i16 = @as(i16, store[a_off]);
    const nnz: i16 = @as(i16, store[a_off + 1]);
    const rp: i16 = a_off + 2; const ci: i16 = rp + nrows + 1; const va: i16 = ci + nnz;
    var row = @get_dsd(mem1d_dsd, .{ .tensor_access = |i|{1} -> store[i] });
    row = @set_dsd_length(row, @as(u16, N));
    var r: i16 = 0;
    while (r < nrows) : (r += 1) {
        var k: i16 = @as(i16, store[rp + r]); const kend: i16 = @as(i16, store[rp + r + 1]);
        var P = @increment_dsd_offset(row, p_off + r * N, f32);
        while (k < kend) : (k += 1) {
            var X = @increment_dsd_offset(row, x_off + @as(i16, store[ci + k]) * N, f32);
            @fmacs(P, P, X, store[va + k]);
        }
    }
}
fn spmv_coo(p_off: i16, a_off: i16, x_off: i16) void {
    const nnz: i16 = @as(i16, store[a_off]);
    const ri: i16 = a_off + 1; const ci: i16 = ri + nnz; const va: i16 = ci + nnz;
    var k: i16 = 0;
    while (k < nnz) : (k += 1) {
        const r: i16 = @as(i16, store[ri + k]);
        store[p_off + r] = store[p_off + r] + store[va + k] * store[x_off + @as(i16, store[ci + k])];
    }
}
fn spmm_coo(p_off: i16, a_off: i16, x_off: i16, N: i16) void {
    const nnz: i16 = @as(i16, store[a_off]);
    const ri: i16 = a_off + 1; const ci: i16 = ri + nnz; const va: i16 = ci + nnz;
    var row = @get_dsd(mem1d_dsd, .{ .tensor_access = |i|{1} -> store[i] });
    row = @set_dsd_length(row, @as(u16, N));
    var k: i16 = 0;
    while (k < nnz) : (k += 1) {
        var P = @increment_dsd_offset(row, p_off + @as(i16, store[ri + k]) * N, f32);
        var X = @increment_dsd_offset(row, x_off + @as(i16, store[ci + k]) * N, f32);
        @fmacs(P, P, X, store[va + k]);
    }
}
fn spmv_ell(p_off: i16, a_off: i16, x_off: i16) void {
    const nrows: i16 = @as(i16, store[a_off]);
    const L: i16 = @as(i16, store[a_off + 1]);
    const ci: i16 = a_off + 2; const va: i16 = ci + nrows * L;
    var r: i16 = 0;
    while (r < nrows) : (r += 1) {
        var acc: f32 = store[p_off + r];
        var q: i16 = r * L; const qend: i16 = q + L;
        while (q < qend) : (q += 1) { acc += store[va + q] * store[x_off + @as(i16, store[ci + q])]; }
        store[p_off + r] = acc;
    }
}
fn spmm_ell(p_off: i16, a_off: i16, x_off: i16, N: i16) void {
    const nrows: i16 = @as(i16, store[a_off]);
    const L: i16 = @as(i16, store[a_off + 1]);
    const ci: i16 = a_off + 2; const va: i16 = ci + nrows * L;
    var row = @get_dsd(mem1d_dsd, .{ .tensor_access = |i|{1} -> store[i] });
    row = @set_dsd_length(row, @as(u16, N));
    var r: i16 = 0;
    while (r < nrows) : (r += 1) {
        var P = @increment_dsd_offset(row, p_off + r * N, f32);
        var q: i16 = r * L; const qend: i16 = q + L;
        while (q < qend) : (q += 1) {
            var X = @increment_dsd_offset(row, x_off + @as(i16, store[ci + q]) * N, f32);
            @fmacs(P, P, X, store[va + q]);
        }
    }
}
fn spmv_dia(p_off: i16, a_off: i16, x_off: i16) void {
    const nrows: i16 = @as(i16, store[a_off]);
    const ncols: i16 = @as(i16, store[a_off + 1]);
    const nd: i16 = @as(i16, store[a_off + 2]);
    const offs: i16 = a_off + 3; const va: i16 = offs + nd; const scratch: i16 = va + nd * nrows;
    var vec = @get_dsd(mem1d_dsd, .{ .tensor_access = |i|{1} -> store[i] });
    var dd: i16 = 0;
    while (dd < nd) : (dd += 1) {
        const off: i16 = @as(i16, store[offs + dd]);
        var rlo: i16 = 0; if (off < 0) { rlo = -off; }
        var rhi: i16 = nrows; if (ncols - off < nrows) { rhi = ncols - off; }
        const len: i16 = rhi - rlo;
        if (len <= 0) { continue; }
        var V = @increment_dsd_offset(@set_dsd_length(vec, @as(u16, len)), va + dd * nrows + rlo, f32);
        var X = @increment_dsd_offset(@set_dsd_length(vec, @as(u16, len)), x_off + rlo + off, f32);
        var T = @increment_dsd_offset(@set_dsd_length(vec, @as(u16, len)), scratch + rlo, f32);
        var P = @increment_dsd_offset(@set_dsd_length(vec, @as(u16, len)), p_off + rlo, f32);
        @fmuls(T, V, X);
        @fadds(P, P, T);
    }
}
fn spmm_dia(p_off: i16, a_off: i16, x_off: i16, N: i16) void {
    const nrows: i16 = @as(i16, store[a_off]);
    const ncols: i16 = @as(i16, store[a_off + 1]);
    const nd: i16 = @as(i16, store[a_off + 2]);
    const offs: i16 = a_off + 3; const va: i16 = offs + nd;
    var row = @get_dsd(mem1d_dsd, .{ .tensor_access = |i|{1} -> store[i] });
    row = @set_dsd_length(row, @as(u16, N));
    var dd: i16 = 0;
    while (dd < nd) : (dd += 1) {
        const off: i16 = @as(i16, store[offs + dd]);
        var rlo: i16 = 0; if (off < 0) { rlo = -off; }
        var rhi: i16 = nrows; if (ncols - off < nrows) { rhi = ncols - off; }
        var r: i16 = rlo;
        while (r < rhi) : (r += 1) {
            var P = @increment_dsd_offset(row, p_off + r * N, f32);
            var X = @increment_dsd_offset(row, x_off + (r + off) * N, f32);
            @fmacs(P, P, X, store[va + dd * nrows + r]);
        }
    }
}
'''


def rank1_kernels(NT, d: Decls):
    """official-Cholesky primitives on an NT x NT row-major tile:
       pivot(T, l, piv, jl): L[jl,jl] = sqrt(T[jl,jl]); l[r] = T[r,jl]/L[jl,jl] for r > jl (0 for r <= jl), written back
       scale(T, piv, l, jl): l[r] = T[r,jl]/piv for all r, written back into column jl
       ger(T, lr, lc):        T[r,:] -= lr[r] * lc[:]   (NT row @fmacs of length NT)"""
    col = d.vec(NT, NT); row = d.vec(NT, 1)
    return f'''fn pivot(T_off: i16, l_off: i16, piv_off: i16, jl: i16) void {{
    const ljj: f32 = math.sqrt_f32(store[T_off + jl * {NT} + jl]);
    store[T_off + jl * {NT} + jl] = ljj; store[piv_off] = ljj;
    const inv: f32 = 1.0 / ljj;
    var L = @increment_dsd_offset({row}, l_off, f32);
    @fmovs(L, 0.0);
    const len: u16 = @as(u16, {NT} - jl - 1);
    if (len > 0) {{
        var lo = @set_dsd_length(@increment_dsd_offset({row}, l_off + jl + 1, f32), len);
        var tc = @set_dsd_length(@increment_dsd_offset({col}, T_off + (jl + 1) * {NT} + jl, f32), len);
        @fmuls(lo, tc, inv);
        @fmovs(tc, lo);
    }}
}}

fn scale(T_off: i16, piv_off: i16, l_off: i16, jl: i16) void {{
    const inv: f32 = 1.0 / store[piv_off];
    var L = @increment_dsd_offset({row}, l_off, f32);
    var tc = @increment_dsd_offset({col}, T_off + jl, f32);
    @fmuls(L, tc, inv);
    @fmovs(tc, L);
}}

fn ger(T_off: i16, lr_off: i16, lc_off: i16) void {{
    var LC = @increment_dsd_offset({row}, lc_off, f32);
    var r: i16 = 0;
    while (r < {NT}) : (r += 1) {{
        var T_row = @increment_dsd_offset({row}, T_off + r * {NT}, f32);
        @fmacs(T_row, T_row, LC, -store[lr_off + r]);
    }}
}}'''


# ---------------------------------------------------------------------------------------------- 2026-11-24
def stencil_kernels(bx, by, d: Decls):
    """Jacobi 5-point on a bx x by row-major tile u with halo strips: n/s (by words), w/e (bx words).
       halo(u, n, s, wv, ev):     extract the tile's top/bottom rows and left/right columns into the 4 strips it SENDS
       stencil(u, tmp, n, s, wv, ev): u <- 1/4 (up + down + left + right) using the received strips.
    All DSD ops; the horizontal shifts run over the flattened tile and the two row-wrap terms are corrected with
    strided column views.  12 DSD ops of length ~bx*by per call; cost_stencil() prices it."""
    L = bx * by
    row = d.vec(by, 1); col = d.vec(bx, by); colm = d.vec(bx - 1, by)
    full = d.vec(L, 1); vsh = d.vec(L - by, 1); hsh = d.vec(L - 1, 1)
    return f'''fn halo(u_off: i16, n_off: i16, s_off: i16, w_off: i16, e_off: i16) void {{
    @fmovs(@increment_dsd_offset({row}, n_off, f32), @increment_dsd_offset({row}, u_off, f32));
    @fmovs(@increment_dsd_offset({row}, s_off, f32), @increment_dsd_offset({row}, u_off + {L - by}, f32));
    @fmovs(@increment_dsd_offset({d.vec(bx, 1)}, w_off, f32), @increment_dsd_offset({col}, u_off, f32));
    @fmovs(@increment_dsd_offset({d.vec(bx, 1)}, e_off, f32), @increment_dsd_offset({col}, u_off + {by - 1}, f32));
}}
fn stencil(u_off: i16, t_off: i16, n_off: i16, s_off: i16, w_off: i16, e_off: i16) void {{
    {d.kw_local} U = @increment_dsd_offset({full}, u_off, f32);
    {d.kw_local} T = @increment_dsd_offset({full}, t_off, f32);
    @fmovs(T, 0.0);
    // vertical neighbours: rows shifted by one row
    @fadds(@increment_dsd_offset({vsh}, t_off, f32), @increment_dsd_offset({vsh}, t_off, f32), @increment_dsd_offset({vsh}, u_off + {by}, f32));
    @fadds(@increment_dsd_offset({vsh}, t_off + {by}, f32), @increment_dsd_offset({vsh}, t_off + {by}, f32), @increment_dsd_offset({vsh}, u_off, f32));
    @fadds(@increment_dsd_offset({row}, t_off, f32), @increment_dsd_offset({row}, t_off, f32), @increment_dsd_offset({row}, n_off, f32));
    @fadds(@increment_dsd_offset({row}, t_off + {L - by}, f32), @increment_dsd_offset({row}, t_off + {L - by}, f32), @increment_dsd_offset({row}, s_off, f32));
    // horizontal neighbours over the flattened tile, then undo the two row-wrap terms and add the strips
    @fadds(@increment_dsd_offset({hsh}, t_off, f32), @increment_dsd_offset({hsh}, t_off, f32), @increment_dsd_offset({hsh}, u_off + 1, f32));
    @fadds(@increment_dsd_offset({hsh}, t_off + 1, f32), @increment_dsd_offset({hsh}, t_off + 1, f32), @increment_dsd_offset({hsh}, u_off, f32));
    @fsubs(@increment_dsd_offset({colm}, t_off + {by - 1}, f32), @increment_dsd_offset({colm}, t_off + {by - 1}, f32), @increment_dsd_offset({colm}, u_off + {by}, f32));
    @fsubs(@increment_dsd_offset({colm}, t_off + {by}, f32), @increment_dsd_offset({colm}, t_off + {by}, f32), @increment_dsd_offset({colm}, u_off + {by - 1}, f32));
    @fadds(@increment_dsd_offset({col}, t_off + {by - 1}, f32), @increment_dsd_offset({col}, t_off + {by - 1}, f32), @increment_dsd_offset({d.vec(bx, 1)}, e_off, f32));
    @fadds(@increment_dsd_offset({col}, t_off, f32), @increment_dsd_offset({col}, t_off, f32), @increment_dsd_offset({d.vec(bx, 1)}, w_off, f32));
    @fmuls(U, T, 0.25);
}}'''


def stencil9_kernels(bx, by, d: Decls):
    """8-neighbour average with two-phase halos.  Strips: w/e (bx words, received), nx/sx (by+2 words, received,
    [corner, row, corner]).  halo_ew(u, wl, er): the tile's left/right columns.  halo_ns(u, nx, sx, w, e): the
    top/bottom rows extended with the endpoints of the received w/e halos (those ARE the diagonal corners of
    the column neighbours).  stencil9: 5-point part as stencil(), then the four diagonals as flattened shifts
    by by+-1 with strided wrap corrections; the row strips carry the corners, so no scalar corner adds."""
    L = bx * by
    row = d.vec(by, 1); rowm = d.vec(by - 1, 1); col = d.vec(bx, by); colm = d.vec(bx - 1, by); colmm = d.vec(bx - 2, by)
    vb = d.vec(bx, 1); vbm = d.vec(bx - 1, 1); vbmm = d.vec(bx - 2, 1)
    full = d.vec(L, 1); vsh = d.vec(L - by, 1); hsh = d.vec(L - 1, 1); dp = d.vec(L - by - 1, 1); dm = d.vec(L - by + 1, 1)
    inc = lambda v, off: f"@increment_dsd_offset({v}, {off}, f32)"
    add = lambda dst, src: f"@fadds({dst}, {dst}, {src});"
    sub = lambda dst, src: f"@fsubs({dst}, {dst}, {src});"
    body = [
        f"{d.kw_local} U = {inc(full, 'u_off')};", f"{d.kw_local} T = {inc(full, 't_off')};", "@fmovs(T, 0.0);",
        # 5-point part (north/south rows sit at nx_off+1 / sx_off+1)
        add(inc(vsh, 't_off'), inc(vsh, f'u_off + {by}')), add(inc(vsh, f't_off + {by}'), inc(vsh, 'u_off')),
        add(inc(row, 't_off'), inc(row, 'nx_off + 1')), add(inc(row, f't_off + {L - by}'), inc(row, 'sx_off + 1')),
        add(inc(hsh, 't_off'), inc(hsh, 'u_off + 1')), add(inc(hsh, 't_off + 1'), inc(hsh, 'u_off')),
        sub(inc(colm, f't_off + {by - 1}'), inc(colm, f'u_off + {by}')), sub(inc(colm, f't_off + {by}'), inc(colm, f'u_off + {by - 1}')),
        add(inc(col, f't_off + {by - 1}'), inc(vb, 'e_off')), add(inc(col, 't_off'), inc(vb, 'w_off')),
        # SE: u[i+1, j+1] = flat + by + 1
        add(inc(dp, 't_off'), inc(dp, f'u_off + {by + 1}')),
        sub(inc(colmm, f't_off + {by - 1}'), inc(colmm, f'u_off + {2 * by}')),
        add(inc(colm, f't_off + {by - 1}'), inc(vbm, 'e_off + 1')), add(inc(row, f't_off + {L - by}'), inc(row, 'sx_off + 2')),
        # SW: u[i+1, j-1] = flat + by - 1
        add(inc(dm, 't_off'), inc(dm, f'u_off + {by - 1}')),
        sub(inc(col, 't_off'), inc(col, f'u_off + {by - 1}')),
        add(inc(colm, 't_off'), inc(vbm, 'w_off + 1')), add(inc(row, f't_off + {L - by}'), inc(row, 'sx_off')),
        # NE: u[i-1, j+1] = flat - (by - 1)
        add(inc(dm, f't_off + {by - 1}'), inc(dm, 'u_off')),
        sub(inc(col, f't_off + {by - 1}'), inc(col, 'u_off')),
        add(inc(colm, f't_off + {2 * by - 1}'), inc(vbm, 'e_off')), add(inc(row, 't_off'), inc(row, 'nx_off + 2')),
        # NW: u[i-1, j-1] = flat - (by + 1)
        add(inc(dp, f't_off + {by + 1}'), inc(dp, 'u_off')),
        sub(inc(colmm, f't_off + {2 * by}'), inc(colmm, f'u_off + {by - 1}')),
        add(inc(colm, f't_off + {by}'), inc(vbm, 'w_off')), add(inc(row, 't_off'), inc(row, 'nx_off')),
        "@fmuls(U, T, 0.125);",
    ]
    return f'''fn halo_ew(u_off: i16, w_off: i16, e_off: i16) void {{
    @fmovs({inc(vb, 'w_off')}, {inc(col, 'u_off')});
    @fmovs({inc(vb, 'e_off')}, {inc(col, f'u_off + {by - 1}')});
}}
fn halo_ns(u_off: i16, nx_off: i16, sx_off: i16, w_off: i16, e_off: i16) void {{
    store[nx_off] = store[w_off]; store[nx_off + {by + 1}] = store[e_off];
    store[sx_off] = store[w_off + {bx - 1}]; store[sx_off + {by + 1}] = store[e_off + {bx - 1}];
    @fmovs({inc(row, 'nx_off + 1')}, {inc(row, 'u_off')});
    @fmovs({inc(row, 'sx_off + 1')}, {inc(row, f'u_off + {L - by}')});
}}
fn stencil9(u_off: i16, t_off: i16, nx_off: i16, sx_off: i16, w_off: i16, e_off: i16) void {{
    ''' + "\n    ".join(body) + "\n}"


def cost_stencil9(bx, by):
    """28 DSD ops of length ~bx*by (UNCALIBRATED, same rate assumptions as cost_stencil)"""
    return 28 * (13.6 + bx * by / 1.141)


def transpose_kernel(b, d: Decls):
    """At = A^T for a b x b row-major tile: one mem4d copy with transposed access on the destination"""
    src = d.mem4d(f"m4_tr_src_{b}", b, b, f"store[r * {b} + c]")
    dst = d.mem4d(f"m4_tr_dst_{b}", b, b, f"store[c * {b} + r]")
    return f'''fn transpose(dst_off: i16, src_off: i16) void {{
    @fmovs(@increment_dsd_offset({dst}, dst_off, f32), @increment_dsd_offset({src}, src_off, f32));
}}'''


def cost_stencil(bx, by):
    """12 DSD ops of length ~bx*by at the simd rate 1.141 elem/cycle with 13.6 issue each (outer-product fit,
    pe_bench v1 simulator): UNCALIBRATED for this kernel"""
    L = bx * by
    return 12 * (13.6 + L / 1.141)


def cost_halo(bx, by):
    return 4 * 13.6 + 2 * (bx + by) / 1.141


def kernel_library(bm, bk, bn, target, matvec_dims=(1, 1), dtype="f32", stencil_dims=None, transpose_b=None, tiles=None, stmt_kernels=None):
    """the op table for the interpreter: GEMM-NN (+/-), GEMM-NT (C -= A B^T), TRSM-left, TRSM-right-T, CHOL, MATVEC,
    rank-1 primitives.  dtype f32 or f16: the f16 library is the f32 text with the type and the vector builtins
    substituted (@fmach/@fmulh/@faddh/@fsubh/@fmovh), the DSR/@map GEMM form replaced by row-@fmach on hardware
    (f16 DSR form not validated yet), and sqrt computed in f32."""
    if dtype == "f16":
        text, forms = kernel_library(bm, bk, bn, target, matvec_dims=matvec_dims, dtype="f32", stencil_dims=stencil_dims, transpose_b=transpose_b, tiles=tiles, stmt_kernels=stmt_kernels)
        text = (text.replace("f32", "f16").replace("@fmacs(", "@fmach(").replace("@fmuls(", "@fmulh(").replace("@fadds(", "@faddh(")
                    .replace("@fsubs(", "@fsubh(").replace("@fmovs(", "@fmovh(")
                    .replace("math.sqrt_f16(store[", "@as(f16, math.sqrt_f32(@as(f32, store[").replace("+ jl]);\n    store[T_off", "+ jl])));\n    store[T_off")
                    .replace("const ljj: f16 = @as(f16, math.sqrt_f32(@as(f32, store[T_off + jl * ", "const ljj: f16 = @as(f16, math.sqrt_f32(@as(f32, store[T_off + jl * "))
        # chol's scalar sqrt line
        text = text.replace("const ljj: f16 = math.sqrt_f16(s);", "const ljj: f16 = @as(f16, math.sqrt_f32(@as(f32, s)));")
        return text, {k: v + "/f16" for k, v in forms.items()}
    d = Decls("var" if target == "wse3-hw" else "const"); forms = {}
    A, B, C = rowmajor(bm, bk), rowmajor(bk, bn), rowmajor(bm, bn)
    ga, forms["gemm_add"] = gemm("gemm_add", A, B, C, +1, target, d)
    gs, forms["gemm_sub"] = gemm("gemm_sub", A, B, C, -1, target, d)
    Bt = rowmajor(bn, bk).T                                          # B stored bn x bk row-major, used transposed
    gnt, forms["gemmnt"] = gemm("gemmnt", A, Bt, C, -1, target, d)
    L = rowmajor(bm, bm)
    tl = trsm_left("trsm", L, rowmajor(bm, bn), rowmajor(bm, bn), d)
    tr = trsm_right_t("trsmrt", rowmajor(bn, bn), rowmajor(bm, bn), rowmajor(bm, bn), d)
    ch = chol("chol", rowmajor(bm, bm), rowmajor(bm, bm))
    mv = matvec("matvec", matvec_dims[0], matvec_dims[1], d, target); forms["matvec"] = "dsrmap"
    r1 = rank1_kernels(matvec_dims[0], d)
    extra = ["fn fmins(a: f32, b: f32) f32 { if (a < b) { return a; } return b; }\nfn fmaxs(a: f32, b: f32) f32 { if (a > b) { return a; } return b; }\n", csr_kernels(d)]
    for f_ in ("csr", "coo", "ell", "dia"): forms[f"spmv_{f_}"] = "scalar" if f_ != "dia" else "dsd-diag"; forms[f"spmm_{f_}"] = "dsd-row"
    if stencil_dims:
        extra.append(stencil_kernels(stencil_dims[0], stencil_dims[1], d)); forms["stencil"] = "dsd12"
        if stencil_dims[0] >= 3 and stencil_dims[1] >= 3:
            extra.append(stencil9_kernels(stencil_dims[0], stencil_dims[1], d)); forms["stencil9"] = "dsd28"
    if transpose_b:
        extra.append(transpose_kernel(transpose_b, d)); forms["transpose"] = "mem4d"
    if tiles:
        # tiles: ordered list of (name, tilegen.Kernel, b): vectorised by tilegen, dispatched by id (op TILE 26)
        import sys as _s, os as _o; _s.path.insert(0, _o.path.normpath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), ".."))); import tilegen
        cases = []; bodies = {}
        for tid, K in enumerate(tiles):
            text, rep = tilegen.emit(K, tilegen.strides_of(K), d)
            # identical kernels up to their own name and argument names (the ping-pong frames of a stencil: update0
            # reads x and writes xB, update1 the reverse) share one body; the second is a one-line forwarder.
            # Code bytes count against the 44 KB PE (2026-12-01, review against the hand-written stencils).
            import re as _re
            key = _re.sub(r"\btile_" + _re.escape(K.name) + r"\b", "tile_SELF", text)
            for i_, a_ in enumerate(K.args()): key = _re.sub(r"\b" + _re.escape(a_) + r"_(off|q)\b", f"ARG{i_}_\\1", key)
            if key in bodies:
                first = bodies[key]
                fwd = ", ".join(f"{a_}_q" if a_ in getattr(K, "streams", {}) else f"{a_}_off" for a_ in K.args())
                sig = ", ".join(f"{a_}_q: i16" if a_ in getattr(K, "streams", {}) else f"{a_}_off: i16" for a_ in K.args())
                extra.append(f"fn tile_{K.name}({sig}) void {{ tile_{first}({fwd}); }}")
                forms[K.name] = f"= tile_{first}"
            else:
                bodies[key] = K.name; extra.append(text)
                forms[K.name] = f"tilegen v{rep['vector']}/s{rep['scalar']}"
            args = ", ".join(f"a{i + 2}" for i in range(len(K.args())))
            cases.append(f"        {tid} => {{ tile_{K.name}({args}); }},")
        extra.append("fn tile_dispatch(a1: i16, a2: i16, a3: i16, a4: i16, a5: i16, a6: i16, a7: i16) void {\n    switch (a1) {\n" + "\n".join(cases) + "\n        else => {},\n    }\n}")
    if stmt_kernels:
        # generated statement kernels (kernelgen.Spec): one fn each + stmt_dispatch (op STMT 40)
        import sys as _s, os as _o; _s.path.insert(0, _o.path.normpath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), ".."))); import kernelgen
        extra.append(kernelgen.dispatch_csl(stmt_kernels))
        for sp in stmt_kernels: forms[sp.name] = "generated " + ("dsd-row" if sp.free_in_out else "scalar")
    text = "\n".join([DSR_DECLS, d.text(), "", ga, "", gs, "", gnt, "", tl, "", tr, "", ch, "", mv, "", r1] + extra)
    return text, forms

if __name__ == "__main__":
    for tgt in ("wse3-sim-1.4", "wse3-hw"):
        for shape in ((8, 8, 8), (16, 16, 16), (2, 32, 128), (8, 64, 8)):
            bm, bk, bn = shape
            print(tgt, shape, "GEMM-NN form:", choose_gemm_form(rowmajor(bm, bk), rowmajor(bk, bn), rowmajor(bm, bn), tgt))
    text, forms = kernel_library(8, 8, 8, "wse3-hw")
    print("\nhw 8x8x8 library forms:", forms, "\n", text.count("\n"), "lines")


# ---------------------------------------------------------------------------- variant: operands in separate named arrays
def gemm_arrays(name, A: Op, B: Op, C: Op, Aname, Bname, Cname, sign, target, d: Decls, form=None, dtype="f32"):
    """same forms as gemm(), for kernels whose operands are whole arrays (MeshGEMM's A0/A1/B0/B1/C) rather than
    offsets into one store; no runtime base offsets, loop indices only"""
    bm, bk, bn = C.rows, A.cols, C.cols
    form = form or choose_gemm_form(A, B, C, target)[0]
    # f16 DSR/@map (@fmach via DSRs) measured 0.227 c/flop at 16^3 on CS-3 (gemm_3col probe, 2026-11-10): keep dsrmap
    s = "" if sign > 0 else "-"
    T = dtype; MUL, ADD, SUB, FMAC = ("@fmulh", "@faddh", "@fsubh", "@fmach") if dtype == "f16" else ("@fmuls", "@fadds", "@fsubs", "@fmacs")
    def vec(arr, length, stride):
        nm = f"dsd_{arr}_l{length}_s{stride}"
        d.items[nm] = f"{d.kw} {nm} = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{length}}} -> {arr}[i * {stride}] }});"
        return nm
    if form == "dsrmap":
        Crow = vec(Cname, bn, C.cs); Brow = vec(Bname, bn, B.cs); Acol = vec(Aname, bm, A.rs)
        step = f"fmac_step_{name}"
        return f'''fn {step}(a: {T}) void {{ {FMAC}(dsr_dest1, dsr_src0_1, dsr_src1_1, {s}a); }}
fn {name}() void {{
    var t: i16 = 0;
    while (t < {bk}) : (t += 1) {{
        var Bt = @increment_dsd_offset({Brow}, t * {B.rs}, {T});
        var At = @increment_dsd_offset({Acol}, t * {A.cs}, {T});
        @load_to_dsr(dsr_dest1, {Crow}, .{{ .save_address = true }});
        @load_to_dsr(dsr_src0_1, {Crow}, .{{ .save_address = true }});
        @load_to_dsr(dsr_src1_1, Bt, .{{ .save_address = false }});
        @map({step}, At);
    }}
}}''', form
    if form == "outer":
        C2 = d.mem4d(f"m4_{Cname}_{name}", bm, bn, f"{Cname}[r * {C.rs} + c * {C.cs}]")
        T2 = d.mem4d(f"m4_tmp_{name}", bm, bn, f"tmp[r * {bn} + c]")
        Ab = d.mem4d(f"m4_{Aname}_{name}", bm, bn, f"{Aname}[r * {A.rs}]")
        Bb = d.mem4d(f"m4_{Bname}_{name}", bm, bn, f"{Bname}[c * {B.cs}]")
        acc = ADD if sign > 0 else SUB
        kw = d.kw_local
        return f'''fn {name}() void {{
    var t: i16 = 0;
    while (t < {bk}) : (t += 1) {{
        {kw} At = @increment_dsd_offset({Ab}, t * {A.cs}, {T});
        {kw} Bt = @increment_dsd_offset({Bb}, t * {B.rs}, {T});
        {MUL}({T2}, At, Bt);
        {acc}({C2}, {C2}, {T2});
    }}
}}''', form
    Crow = vec(Cname, bn, C.cs); Brow = vec(Bname, bn, B.cs)
    return f'''fn {name}() void {{
    var r: i16 = 0;
    while (r < {bm}) : (r += 1) {{
        var C_row = @increment_dsd_offset({Crow}, r * {C.rs}, {T});
        var t: i16 = 0;
        while (t < {bk}) : (t += 1) {{
            {FMAC}(C_row, C_row, @increment_dsd_offset({Brow}, t * {B.rs}, {T}), {s}{Aname}[r * {A.rs} + t * {A.cs}]);
        }}
    }}
}}''', "rowfmacs"


# ---------------------------------------------------------------------------------------------------------------
# batch4 emitter bug 2 (2026-12-01): every package carried the whole kernel library and a dispatch table over every
# opcode, so a package's .text held kernels it never ran and the ring/seg path referenced functions it had pruned.
# prune_library keeps only the top-level functions reachable from `roots` (names used by the dispatch cases that the
# program actually contains and by the fixed part of the PE program) and drops file-scope DSD/DSR declarations that
# no kept function references, which also returns their DSRs.
import re as _re

def _split_top_level(text):
    """-> list of (kind, name, chunk): kind 'fn' for a top-level function (name = its identifier), 'decl' for a
    top-level var/const line (name = identifier), 'other' for anything else (comments, blank lines)."""
    out = []; i = 0; lines = text.split("\n"); n = len(lines)
    while i < n:
        ln = lines[i]
        m = _re.match(r"\s*fn\s+([A-Za-z_][A-Za-z_0-9]*)\s*\(", ln)
        if m:
            depth = 0; j = i; started = False
            while j < n:
                depth += lines[j].count("{") - lines[j].count("}")
                if "{" in lines[j]: started = True
                if started and depth == 0: break
                j += 1
            out.append(("fn", m.group(1), "\n".join(lines[i:j + 1]))); i = j + 1; continue
        m = _re.match(r"\s*(?:var|const)\s+([A-Za-z_][A-Za-z_0-9]*)", ln)
        if m: out.append(("decl", m.group(1), ln)); i += 1; continue
        out.append(("other", None, ln)); i += 1
    return out

def prune_library(text, roots):
    """keep the functions reachable from `roots` (iterable of identifiers), then the declarations they reference."""
    parts = _split_top_level(text)
    fns = {name: chunk for kind, name, chunk in parts if kind == "fn"}
    ident = lambda chunk: set(_re.findall(r"[A-Za-z_][A-Za-z_0-9]*", chunk))
    keep = set(); todo = [r for r in roots if r in fns]
    while todo:
        f = todo.pop()
        if f in keep: continue
        keep.add(f)
        todo.extend(g for g in ident(fns[f]) if g in fns and g not in keep)
    used = set()
    for f in keep: used |= ident(fns[f])
    # declarations referenced by kept declarations too (2026-12-02: the tile scratch array `tile_tmp` is referenced only
    # by the DSDs declared over it; without the closure it was pruned and cslc reported an undeclared identifier, batch8)
    decls = {name: chunk for kind, name, chunk in parts if kind == "decl"}
    grow = True
    while grow:
        grow = False
        for name in list(used):
            if name in decls:
                new = ident(decls[name]) - used
                if new: used |= new; grow = True
    out = []
    for kind, name, chunk in parts:
        if kind == "fn" and name not in keep: continue
        if kind == "decl" and name not in used: continue
        out.append(chunk)
    return "\n".join(out), keep
