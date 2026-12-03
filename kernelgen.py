"""
Tile-kernel generator for index statements (docs/sparse_unified_design.md step D, 2026-11-27).

A Spec is (statement, format per input operand, output format).  From it this module generates, from ONE loop
structure, three things that must agree:
    csl(spec)     the CSL function text (scalar loops over the packed sparse tiles, one vector @fmacs per stored
                  entry where the statement has a free dense index in the output)
    numpy(spec)   the same loops in python on the packed store (interp_numpy opcode 40)
    cycles(spec)  the cost formula on the tile statistics
so a kernel that the executor validates is the kernel the carrier runs.  localgen.csr_kernels's hand-written
spmv/spmm csr/coo are the first regression targets (same packed layouts): the generated kernels replace them for
statements and formats that have no hand-written kernel (SDDMM, block SpGEMM, ...).

Loop structure (the only algorithm here):
    driver   the first sparse input operand; its nonzeros are iterated by format
                 csr  [nrows, nnz, rowptr[nrows+1], col[nnz], val[nnz]]     r loop, k in rowptr[r]..rowptr[r+1]
                 coo  [nnz, row[nnz], col[nnz], val[nnz]]                   k loop
             and bind its two indices (r, c) and its value
    then, for every other input operand:
       dense   indexed by bound indices and at most one free dense index d; a dense tile is row-major with the
               row length N (the runtime argument); address = off + bound_row * N + (d | bound_col)
       csr     a secondary sparse operand whose FIRST index is already bound (SpGEMM's B[j,k] with j bound by A):
               iterate its row, binding its second index and value
    output   dense (row-major, row length N when it carries the free index) or "pattern": the values in the
             driver's nonzero order (SDDMM's C on the pattern S: C's tile is a vector of nnz words)
    body     if the free dense index d is in the output: one @fmacs of length N (vector);
             if d is reduced (in inputs only): a scalar dot loop of length N;
             otherwise a scalar fma.
Formats ell / dia keep their hand-written kernels (they are not driver formats here yet).
"""
from __future__ import annotations
import re, json
from dataclasses import dataclass, field
from typing import Tuple
import numpy as np

OPCODE = 40   # emit_interp.OP["STMT"]: a1 = kernel id, a2 = out offset, a3..a5 = input offsets, a6 = N (dense row length)


class DriverFormat:
    """a DRIVER format plugin (agent/prompts/format_api.md): how a sparse tile is packed into the f32 store and how its
    nonzeros are iterated.  Everything else (addressing of the other operands, the body, the numpy semantics, the
    cost) is derived by Spec from this one description, so a plugin is validated by the same executor that validates
    the built-in csr / coo.  Subclass and register with register_format()."""
    name = "?"
    def pack(self, tile: np.ndarray) -> np.ndarray: raise NotImplementedError          # dense tile -> packed f32 vector
    def words(self, tile) -> int: return int(self.pack(tile).size)
    def csl_header(self, d: str) -> list: raise NotImplementedError                     # CSL lines: consts from the header at store offset `d`
    def csl_loop(self, body: list) -> list: raise NotImplementedError                   # CSL lines: loops binding r, c (i16), v (f32), k (nonzero index) around `body`
    def py_iter(self, s, d: int):           raise NotImplementedError                   # python: yield (r, c, v, k) from the packed tile at s[d:]
    def per_nnz(self) -> float:             return 7.0                                 # modelled cycles per stored entry (loop + loads + fma)
    def per_row(self) -> float:             return 0.0                                 # modelled cycles per row of the loop structure
    def stored(self, st) -> float:          return st["nnz"]                           # stored entries incl. padding, from sparse.tile_stats


class CsrFormat(DriverFormat):
    """[nrows, nnz, rowptr[nrows+1], col[nnz], val[nnz]]"""
    name = "csr"
    def pack(self, tile):
        import sparse as SP; return SP.pack_tile(tile, "csr")
    def csl_header(self, d):
        return [f"    const nrows: i16 = @as(i16, store[{d}]); const nnz: i16 = @as(i16, store[{d} + 1]);",
                f"    const rp: i16 = {d} + 2; const ci: i16 = rp + nrows + 1; const va: i16 = ci + nnz;"]
    def csl_loop(self, body):
        return (["    var r: i16 = 0;", "    while (r < nrows) : (r += 1) {",
                 "        var k: i16 = @as(i16, store[rp + r]); const kend: i16 = @as(i16, store[rp + r + 1]);",
                 "        while (k < kend) : (k += 1) {", "            const c: i16 = @as(i16, store[ci + k]); const v: f32 = store[va + k];"]
                + ["            " + b for b in body] + ["        }", "    }"])
    def py_iter(self, s, d):
        nrows = int(s[d]); nnz = int(s[d + 1]); rp = d + 2; ci = rp + nrows + 1; va = ci + nnz
        for r in range(nrows):
            for k in range(int(s[rp + r]), int(s[rp + r + 1])): yield r, int(s[ci + k]), float(s[va + k]), k
    def per_nnz(self):
        import sparse as SP; return SP.SPMV_CYC_PER_NZ
    def per_row(self):
        import sparse as SP; return SP.SPMV_ROW


class CooFormat(DriverFormat):
    """[nnz, row[nnz], col[nnz], val[nnz]]"""
    name = "coo"
    def pack(self, tile):
        import sparse as SP; return SP.pack_tile(tile, "coo")
    def csl_header(self, d):
        return [f"    const nnz: i16 = @as(i16, store[{d}]); const ri: i16 = {d} + 1; const ci: i16 = ri + nnz; const va: i16 = ci + nnz;"]
    def csl_loop(self, body):
        return (["    var k: i16 = 0;", "    while (k < nnz) : (k += 1) {",
                 "        const r: i16 = @as(i16, store[ri + k]); const c: i16 = @as(i16, store[ci + k]); const v: f32 = store[va + k];"]
                + ["        " + b for b in body] + ["    }"])
    def py_iter(self, s, d):
        nnz = int(s[d]); ri = d + 1; ci = ri + nnz; va = ci + nnz
        for k in range(nnz): yield int(s[ri + k]), int(s[ci + k]), float(s[va + k]), k
    def per_nnz(self):
        import sparse as SP; return SP.SPMV_COO_PER_NZ


FORMATS = {"csr": CsrFormat(), "coo": CooFormat()}


def register_format(fmt: DriverFormat):
    """add a driver format (an agent submission that passed agent/format_harness.py); it becomes available to Spec,
    to sparse.pack_tile / tile_words / tile_cycles (so choose_formats('auto') can pick it) and to the packages"""
    FORMATS[fmt.name] = fmt
    import sparse as SP
    SP.PLUGIN_FORMATS[fmt.name] = fmt
    return fmt


@dataclass
class Spec:
    stmt: str                       # "C[i,k] += A[i,j] * B[j,k]"
    formats: Tuple[str, ...]        # per input operand, in statement order: "dense" | "csr" | "coo"
    out_format: str = "dense"       # "dense" | "pattern"
    name: str = ""

    def __post_init__(self):
        lhs, rhs = re.split(r"\+=|=", self.stmt, maxsplit=1)
        term = lambda t: (re.match(r"\s*(\w+)\s*\[([^\]]*)\]", t).group(1), tuple(x.strip() for x in re.match(r"\s*(\w+)\s*\[([^\]]*)\]", t).group(2).split(",")))
        self.out, self.oidx = term(lhs); self.ins = [term(t) for t in rhs.split("*")]
        assert len(self.ins) == len(self.formats), "one format per input operand"
        self.key = re.sub(r"\s", "", self.stmt)
        if not self.name: self.name = "k_" + re.sub(r"[^A-Za-z0-9]", "", self.out + "".join(n for n, _ in self.ins)) + "_" + "_".join(self.formats) + ("_p" if self.out_format == "pattern" else "")
        self._plan()

    def _plan(self):
        drv = next(k for k, f in enumerate(self.formats) if f in FORMATS)
        self.driver = drv; dn, didx = self.ins[drv]
        assert len(didx) == 2, "the driver must be a 2-index sparse operand"
        bound = {didx[0]: "r", didx[1]: "c"}
        self.others = []                       # (operand position, kind, info)
        free = None; secondary = None
        for k, (n, idx) in enumerate(self.ins):
            if k == drv: continue
            f = self.formats[k]
            if f == "dense":
                unb = [i for i in idx if i not in bound]
                assert len(unb) <= 1, f"dense operand {n} has {len(unb)} free indices"
                if unb:
                    assert free is None or free == unb[0], "one free dense index per statement"; free = unb[0]
                self.others.append((k, "dense", idx))
            elif f == "csr":
                assert idx[0] in bound and idx[1] not in bound, f"secondary csr operand {n} must be indexed (bound, new)"
                assert secondary is None; secondary = k; bound[idx[1]] = "s"
                self.others.append((k, "csr", idx))
            else: raise ValueError(f"secondary format {f}")
        self.free = free; self.secondary = secondary; self.bound = bound
        self.free_in_out = free is not None and free in self.oidx
        self.dot = free is not None and free not in self.oidx
        for i in self.oidx: assert i in bound or i == free, f"output index {i} unbound"

    # ------------------------------------------------------------------ CSL
    def csl(self, fname=None):
        fname = fname or self.name; F = FORMATS[self.formats[self.driver]]
        a = {k: f"in{k}" for k in range(len(self.ins))}
        L = [f"fn {fname}(out: i16, in0: i16, in1: i16, in2: i16, N: i16) void {{"]
        L += F.csl_header(a[self.driver])
        if self.free_in_out:
            L += ["    var row = @get_dsd(mem1d_dsd, .{ .tensor_access = |i|{1} -> store[i] });", "    row = @set_dsd_length(row, @as(u16, N));"]
        L += F.csl_loop(self._body_csl(a))
        L.append("}")
        return "\n".join(L)

    def _addr(self, k, idx, var):
        """CSL address expression of a dense operand's element at bound indices (free index -> `var` or row base)"""
        base = f"in{k}"; b = self.bound
        if len(idx) == 1:
            i = idx[0]; return f"{base} + {b[i]}" if i in b else f"{base} + {var}"
        i0, i1 = idx
        rowv = b[i0] if i0 in b else var; colv = b[i1] if i1 in b else var
        if i1 == self.free: return f"{base} + {b[i0]} * N" if var is None else f"{base} + {b[i0]} * N + {var}"
        if i0 == self.free: return f"{base} + {var} * N + {b[i1]}"
        return f"{base} + {rowv} * N + {colv}"

    def _out_addr(self, var=None):
        if self.out_format == "pattern": return "out + k"
        oi = self.oidx; b = self.bound
        if len(oi) == 1: return f"out + {b[oi[0]]}" if oi[0] in b else f"out + {var}"
        i0, i1 = oi
        if i1 == self.free: return f"out + {b[i0]} * N" + (f" + {var}" if var else "")
        if i0 == self.free: return f"out + {var} * N + {b[i1]}"
        return f"out + {b[i0]} * N + {b[i1]}"

    def _body_csl(self, a):
        dense = [(k, idx) for k, kind, idx in self.others if kind == "dense"]
        sec = [(k, idx) for k, kind, idx in self.others if kind == "csr"]
        scal = ["v"] + [f"store[{self._addr(k, idx, None)}]" for k, idx in dense if self.free not in idx]
        vec = [(k, idx) for k, idx in dense if self.free in idx]
        B = []
        if sec:
            k, idx = sec[0]
            B += [f"const srp: i16 = in{k} + 2; const sci: i16 = srp + @as(i16, store[in{k}]) + 1; const sva: i16 = sci + @as(i16, store[in{k} + 1]);",
                  f"var q: i16 = @as(i16, store[srp + c]); const qend: i16 = @as(i16, store[srp + c + 1]);",
                  "while (q < qend) : (q += 1) {", "    const s: i16 = @as(i16, store[sci + q]); const vs: f32 = store[sva + q];"]
            scal.append("vs"); ind = "    "
        else: ind = ""
        if self.free_in_out:
            assert len(vec) == 1
            k, idx = vec[0]
            B += [f"{ind}var O = @increment_dsd_offset(row, {self._out_addr()}, f32);",
                  f"{ind}var X = @increment_dsd_offset(row, {self._addr(k, idx, None)}, f32);",
                  f"{ind}@fmacs(O, O, X, {' * '.join(scal)});"]
        elif self.dot:
            B += [f"{ind}var acc: f32 = 0.0; var t: i16 = 0;", f"{ind}while (t < N) : (t += 1) {{ acc += " + " * ".join(f"store[{self._addr(k, idx, 't')}]" for k, idx in vec) + "; }",
                  f"{ind}store[{self._out_addr()}] += {' * '.join(scal)} * acc;"]
        else:
            B += [f"{ind}store[{self._out_addr()}] += {' * '.join(scal)};"]
        if sec: B.append("}")
        return B

    # ------------------------------------------------------------------ numpy on the packed store
    def run(self, s, out, offs, N):
        """execute on the flat f32 store `s` (interp_numpy): out / offs are store offsets, N the dense row length"""
        d = offs[self.driver]; b = self.bound
        it = FORMATS[self.formats[self.driver]].py_iter(s, d)
        dense = [(k, idx) for k, kind, idx in self.others if kind == "dense"]
        sec = [(k, idx) for k, kind, idx in self.others if kind == "csr"]
        def addr(k, idx, env, var=None):
            if len(idx) == 1: return offs[k] + env.get(idx[0], var if var is not None else 0)
            i0, i1 = idx
            r0 = env.get(i0, var); c0 = env.get(i1, var)
            if i1 == self.free and var is None: return offs[k] + env[i0] * N      # row base
            return offs[k] + r0 * N + c0
        def out_addr(env, knz, var=None):
            if self.out_format == "pattern": return out + knz
            oi = self.oidx
            if len(oi) == 1: return out + env.get(oi[0], var)
            i0, i1 = oi
            if i1 == self.free and var is None: return out + env[i0] * N
            return out + env.get(i0, var) * N + env.get(i1, var)
        for r, c, v, knz in it:
            env = {self.ins[self.driver][1][0]: r, self.ins[self.driver][1][1]: c}
            if sec:
                k, idx = sec[0]; sd = offs[k]; snr = int(s[sd]); snnz = int(s[sd + 1]); srp = sd + 2; sci = srp + snr + 1; sva = sci + snnz
                inner = [(int(s[sci + q]), float(s[sva + q])) for q in range(int(s[srp + c]), int(s[srp + c + 1]))]
            else: inner = [(None, 1.0)]
            for sv, vs in inner:
                e = dict(env)
                if sec: e[sec[0][1][1]] = sv
                scal = v * vs * float(np.prod([s[addr(k, idx, e)] for k, idx in dense if self.free not in idx] or [1.0]))
                vec = [(k, idx) for k, idx in dense if self.free in idx]
                if self.free_in_out:
                    k, idx = vec[0]; o = out_addr(e, knz); x = addr(k, idx, e)
                    s[o:o + N] += scal * s[x:x + N]
                elif self.dot:
                    acc = np.prod([s[addr(k, idx, e, 0):addr(k, idx, e, 0) + N] for k, idx in vec], axis=0).sum()
                    s[out_addr(e, knz)] += scal * acc
                else:
                    s[out_addr(e, knz)] += scal

    # ------------------------------------------------------------------ cost
    def cycles(self, st, N, sec_stats=None):
        """modelled cycles from the driver tile's stats (sparse.tile_stats) -- placeholder constants, to calibrate"""
        import sparse as SP
        F = FORMATS[self.formats[self.driver]]
        nnz, nr = F.stored(st), st["rows"]
        if nnz == 0: return 0.0
        per = F.per_nnz(); rows = nr * F.per_row()
        if self.secondary is not None:
            avg = (sec_stats["nnz"] / max(1, sec_stats["rows"])) if sec_stats else 1.0
            return nnz * avg * SP.SPGEMM_PER_MAC + rows
        if self.free_in_out: return nnz * (SP.SPMM_CYC_PER_NZ + N) + rows
        if self.dot: return nnz * (SP.SDDMM_SETUP_PER_NZ + SP.SDDMM_PER_ELEM * N) + rows
        return nnz * per + rows

    def to_json(self): return {"stmt": self.stmt, "formats": list(self.formats), "out_format": self.out_format, "name": self.name}
    @staticmethod
    def from_json(d): return Spec(d["stmt"], tuple(d["formats"]), d["out_format"], d["name"])


def load_plugin(path):
    """import a driver-format submission file and register its DriverFormat subclass"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fmt_plugin_" + str(abs(hash(path))), path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    cands = [v for v in vars(mod).values() if isinstance(v, type) and issubclass(v, DriverFormat) and v is not DriverFormat]
    assert len(cands) == 1, f"{path}: expected one DriverFormat subclass"
    return register_format(cands[0]())


def dispatch_csl(specs):
    """fn stmt_dispatch: opcode 40's switch over the kernel id"""
    cases = "\n".join(f"        {i} => {{ {sp.name}(a2, a3, a4, a5, a6); }}," for i, sp in enumerate(specs))
    return "\n\n".join(sp.csl() for sp in specs) + "\n\nfn stmt_dispatch(a1: i16, a2: i16, a3: i16, a4: i16, a5: i16, a6: i16) void {\n    switch (a1) {\n" + cases + "\n        else => {},\n    }\n}"


# ---------------------------------------------------------------------- self-test against the hand-written kernels
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler"))
    import sparse as SP, interp_numpy as IN
    rng = np.random.default_rng(0)
    A = SP.sparse_matrix(64, "elem:0.1", seed=0)[:16, :24]; x = rng.standard_normal(24).astype(np.float32); X = rng.standard_normal((24, 8)).astype(np.float32)
    Sm = (SP.sparse_matrix(64, "elem:0.1", seed=1)[:16, :24] != 0).astype(np.float32); Ad = rng.standard_normal((16, 8)).astype(np.float32); Bd = rng.standard_normal((24, 8)).astype(np.float32)
    B2 = SP.sparse_matrix(64, "elem:0.1", seed=2)[:24, :12]
    tests = [
        ("spmv csr", Spec("y[i] += A[i,j] * x[j]", ("csr", "dense")), [SP.pack_tile(A, "csr"), x], 16, 1, A @ x),
        ("spmv coo", Spec("y[i] += A[i,j] * x[j]", ("coo", "dense")), [SP.pack_tile(A, "coo"), x], 16, 1, A @ x),
        ("spmm csr N=8", Spec("C[i,k] += A[i,j] * B[j,k]", ("csr", "dense")), [SP.pack_tile(A, "csr"), X.ravel()], 16 * 8, 8, A @ X),
        ("spmm coo N=8", Spec("C[i,k] += A[i,j] * B[j,k]", ("coo", "dense")), [SP.pack_tile(A, "coo"), X.ravel()], 16 * 8, 8, A @ X),
        ("sddmm csr K=8", Spec("C[i,j] += A[i,k] * B[j,k] * S[i,j]", ("dense", "dense", "csr"), "pattern"), [Ad.ravel(), Bd.ravel(), SP.pack_tile(Sm, "csr")], int(Sm.sum()), 8, ((Ad @ Bd.T) * Sm)[SP._entries(Sm)]),
        ("spgemm csr.csr N=12", Spec("C[i,k] += A[i,j] * B[j,k]", ("csr", "csr")), [SP.pack_tile(A, "csr"), SP.pack_tile(B2, "csr")], 16 * 12, 12, A @ B2),
    ]
    bad = 0
    for nm, sp, ins, out_words, N, ref in tests:
        store = np.zeros(out_words + sum(len(t) for t in ins), np.float32); offs = []; p = out_words
        for t in ins: store[p:p + len(t)] = t; offs.append(p); p += len(t)
        sp.run(store, 0, offs, N)
        err = float(np.abs(store[:out_words] - np.asarray(ref, np.float32).ravel()).max()); bad += err > 1e-4
        print(f"  [{'ok' if err <= 1e-4 else 'FAIL'}] {nm:22s} kernel {sp.name:22s} numpy-on-packed-store vs reference max err {err:.1e}; CSL {len(sp.csl().splitlines())} lines")
    print("dispatch:", dispatch_csl([t[1] for t in tests[:1]]).count("fn "), "fns")
    sys.exit(1 if bad else 0)
