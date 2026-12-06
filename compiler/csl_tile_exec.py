"""
csl_tile_exec.py -- execute the EMITTED CSL text of a tilegen tile kernel in python (2026-11-25).

The numpy executor runs tile kernels from their IR (tilegen.interpret), so a mistake in the CSL emission itself
(offset arithmetic, DSD hoisting, length handling) is invisible to every check short of the SDK simulator.  This
module parses the small CSL subset tilegen emits -- `var x = ...;`, `{ var i: i16 = lo;` / `while (i < hi) : (i += 1) {`,
`store[...] = ...;`, `@fmovs/@fadds/@fsubs/@fmuls/@fmacs(...)`, `@increment_dsd_offset`, `@set_dsd_length` -- and
runs it against a flat `store`, so emitted text can be compared with the IR interpreter on random data.

    python compiler/csl_tile_exec.py            # checks every LIBRARY kernel in both EMIT_FORMs at b = 8 and 16
"""
import os as _os, sys, re, math
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np


class DSD:
    __slots__ = ("off", "len", "stride", "len2", "stride2")
    def __init__(self, off, ln, stride, len2=1, stride2=0): self.off, self.len, self.stride, self.len2, self.stride2 = int(off), int(ln), int(stride), int(len2), int(stride2)
    def idx(self): return (self.off + self.stride2 * np.arange(self.len2)[:, None] + self.stride * np.arange(self.len)[None, :]).ravel()


def _translate(text: str, pyname: str = "_tile"):
    """CSL function text -> python source of  def tile(store, **offs)  (loop variables become python ints)"""
    out = [f"def {pyname}(store, OFFS):"]; depth = 1; stack = []
    head = re.match(r"fn (\w+)\((.*?)\) void \{", text)
    args = [a.split(":")[0].strip() for a in head.group(2).split(",") if a.strip()]
    for a in args: out.append(f"    {a} = OFFS['{a}']")
    def ex(e):
        e = e.replace("@increment_dsd_offset(", "inc(").replace("@set_dsd_length(", "setlen(")
        e = re.sub(r"@as\(u16, (.*?)\)$", r"\1", e.strip())
        e = re.sub(r"@as\(u16, ", "(", e)
        e = e.replace("math.sqrt_f32(", "math.sqrt(").replace(", f32)", ")")
        e = re.sub(r"\bdsd_l(\d+)_s(\d+)_tile_tmp\b", r"DSD(TMPBASE, \1, \2)", e)
        e = re.sub(r"\bdsd2_(\d+)x(\d+)_s(\d+)_(\d+)_tile_tmp\b", r"DSD(TMPBASE, \2, \4, \1, \3)", e)
        # file-scope mem4d bases are variables (tilegen advances broadcast bases in place): read their current value
        e = re.sub(r"\b(dsd2_(\d+)x(\d+)_s(\d+)_(\d+))\b", r"GS.get('\1', DSD(0, \3, \5, \2, \4))", e)
        e = re.sub(r"\btile_tmp\[", "store[TMPBASE + ", e)
        e = re.sub(r"\bdsd_l(\d+)_s(\d+)\b", r"DSD(0, \1, \2)", e)
        return e
    flat = []
    for raw in text.splitlines()[1:]:
        line = raw.strip()
        if line.startswith("{ var d") and line.endswith("; }"):       # materialised one-liner: { var d0 = ...; var d1 = ...; @op(...); }
            flat += [x.strip() + ";" for x in line[1:-1].strip().rstrip(";").split(";") if x.strip()]
        elif line.startswith("@") and "); @" in line:                    # several builtins on one line (vector min: neg, max, neg)
            flat += [x.strip() + ";" for x in line.rstrip(";").split(";") if x.strip()]
        else: flat.append(line)
    for line in flat:
        if not line or line == "}": continue
        ind = "    " * depth
        m = re.match(r"\{ var (\w+): f32 = (.*);$", line)                  # scalar accumulator chain (tilegen AccChain)
        if m: out.append(f"{ind}{m.group(1)} = {ex(m.group(2))}"); continue
        if line.endswith("; }") and line.startswith("store["): line = line[:-2]  # end of an accumulator chain
        m = re.match(r"\{ var (\w+): i16 = (.*);$", line)
        if m: out.append(f"{ind}{m.group(1)} = int({ex(m.group(2))})"); continue
        m = re.match(r"while \((\w+) < (.*)\) : \(\1 \+= 1\) \{$", line)
        if m: out.append(f"{ind}while {m.group(1)} < {ex(m.group(2))}:"); stack.append(m.group(1)); depth += 1; continue
        if line.startswith("} }"):
            v = stack.pop(); out.append(f"{ind}{v} += 1"); depth -= 1; continue
        m = re.match(r"const (\w+): i16 = (.*);$", line)
        if m: out.append(f"{ind}{m.group(1)} = int({ex(m.group(2))})"); continue
        m = re.match(r"var (\w+) = (.*);$", line)
        if m: out.append(f"{ind}{m.group(1)} = {ex(m.group(2))}"); continue
        m = re.match(r"@(fmovs|fadds|fsubs|fmuls|fmacs)\((.*)\);$", line)
        if m: out.append(f"{ind}{m.group(1)}(store, {ex(m.group(2))})"); continue
        m = re.match(r"@(fmaxs|fnegs)\((.*)\);$", line)                  # vector max / negate (the scalar fmaxs helper keeps its name)
        if m: out.append(f"{ind}v_{m.group(1)}(store, {ex(m.group(2))})"); continue
        m = re.match(r"(dsd2_\w+) = (.*);$", line)                       # in-place advance of a file-scope base
        if m: out.append(f"{ind}GS['{m.group(1)}'] = {ex(m.group(2))}"); continue
        m = re.match(r"(\w+) = (.*);$", line)
        if m: out.append(f"{ind}{m.group(1)} = {ex(m.group(2))}"); continue
        m = re.match(r"(store|tile_tmp)\[(.*?)\] = (.*);$", line)
        if m: out.append(f"{ind}store[int({'TMPBASE + ' if m.group(1) == 'tile_tmp' else ''}{ex(m.group(2))})] = {ex(m.group(3))}"); continue
        m = re.match(r"(tile_\w+)\((.*)\);$", line)                    # call of a split helper (tilegen SPLIT_DSD_EXPRS)
        if m: out.append(f"{ind}{m.group(1)}(store, OFFS)"); continue
        raise ValueError(f"csl_tile_exec: cannot translate: {line}")
    return "\n".join(out), args


def _env():
    def inc(d, off): return DSD(d.off + int(off), d.len, d.stride, d.len2, d.stride2)
    def setlen(d, n): return DSD(d.off, int(n), d.stride, d.len2, d.stride2)
    def val(store, x): return store[x.idx()] if isinstance(x, DSD) else float(x)
    def fmovs(store, dst, src): store[dst.idx()] = val(store, src)
    def fadds(store, dst, a, b): store[dst.idx()] = val(store, a) + val(store, b)
    def fsubs(store, dst, a, b): store[dst.idx()] = val(store, a) - val(store, b)
    def fmuls(store, dst, a, s): store[dst.idx()] = val(store, a) * (val(store, s) if isinstance(s, DSD) else float(s))
    def fmacs(store, dst, a, b, s): store[dst.idx()] = val(store, a) + val(store, b) * float(s)
    def v_fmaxs(store, dst, a, b): store[dst.idx()] = np.maximum(val(store, a), val(store, b))
    def v_fnegs(store, dst, a): store[dst.idx()] = -val(store, a)
    return dict(DSD=DSD, inc=inc, setlen=setlen, fmovs=fmovs, fadds=fadds, fsubs=fsubs, fmuls=fmuls, fmacs=fmacs, math=math, np=np, fmins=min, fmaxs=max,
                v_fmaxs=v_fmaxs, v_fnegs=v_fnegs)


def run_text(text: str, store: np.ndarray, offs: dict):
    """text may hold several functions (split helpers followed by the main function); the last one is run"""
    env = _env(); env["TMPBASE"] = int(offs.get("__tmp", 0)); env["GS"] = {}; chunks = re.split(r"(?m)^(?=fn )", text.strip()); chunks = [c for c in chunks if c.strip()]
    for c in chunks[:-1]:
        nm = re.match(r"fn (\w+)", c).group(1); src, _ = _translate(c, nm); exec(src, env)
    src, args = _translate(chunks[-1]); exec(src, env)
    env["_tile"](store, offs)
    moved = {k: v.off for k, v in env["GS"].items() if v.off != 0}
    if moved: raise AssertionError(f"file-scope DSD bases not restored: {moved}")


def check_kernel(name, shapes, seed=0, form=None):
    """emit the kernel, run the emitted text and the IR interpreter on the same random blocks laid out in a flat
    store; return max abs difference"""
    import tilegen, localgen
    if form: tilegen.EMIT_FORM = form
    K = tilegen.instance(name, shapes, streams=[] if name == "stencil_col" else None); d = localgen.Decls("var")
    text, rep = tilegen.emit(K, tilegen.strides_of(K), d)
    rng = np.random.default_rng(seed)
    arrays = {}
    for a, sh in zip(K.args(), K.shapes):
        A = rng.standard_normal(sh).astype(np.float32)
        if name in ("chol",) and a == "A": A = (A @ A.T + sh[0] * np.eye(sh[0])).astype(np.float32)
        if name in ("lu",): A = (A + sh[0] * np.eye(sh[0])).astype(np.float32)
        if name in ("trsm", "trsmrt", "trsm_lu", "trsm_ru") and a in ("L", "LU"): A = (A + sh[0] * np.eye(sh[0])).astype(np.float32)
        arrays[a] = A
    # flat store: blocks back to back with a gap
    tmpw = sum(int(np.prod(sh)) for sh in getattr(K, "tmp", {}).values())
    offs = {}; store = np.zeros(sum(int(np.prod(sh)) + 16 for sh in K.shapes) + 32 + tmpw, np.float32); pos = 8
    for a, sh in zip(K.args(), K.shapes):
        offs[a + "_off"] = pos; store[pos:pos + int(np.prod(sh))] = arrays[a].ravel(); pos += int(np.prod(sh)) + 16
    offs["__tmp"] = pos
    ref = {a: arrays[a].copy() for a in arrays}; tilegen.interpret(K, ref)
    run_text(text, store, offs)
    err = 0.0
    for a, sh in zip(K.args(), K.shapes):
        got = store[offs[a + "_off"]:offs[a + "_off"] + int(np.prod(sh))].reshape(sh)
        err = max(err, float(np.abs(got - ref[a]).max()))
    return err, rep


if __name__ == "__main__":
    import tilegen
    bad = 0
    for form in ("hoisted", "materialised"):
        for b in (8, 16):
            for name in sorted(tilegen.LIBRARY):
                if name == "stencil": continue                              # stream operands: no fabric here
                nargs = {"lu": 1, "chol": 2, "stencil_col": 6}.get(name, 3)
                shapes = [(b * b,)] * 6 if name == "stencil_col" else [(b, b)] * nargs     # stencil_col: six Z-columns, all in memory (streams=[])
                err, rep = check_kernel(name, shapes, form=form)
                flag = "" if err < 1e-3 else "   <-- MISMATCH"; bad += err >= 1e-3
                print(f"{form:12s} b={b:2d} {name:10s} emitted-CSL vs IR max abs diff {err:.2e}  {rep}{flag}")
    sys.exit(1 if bad else 0)
