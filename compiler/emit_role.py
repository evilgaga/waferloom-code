"""
emit_role.py -- the ROLE PROGRAM: one pe.csl for every PE, parameters (px, py), code size O(1) in n (2026-11-25).

Input: blockprog.Program + parametric.lower() (per-PE per-level descriptors).  Output: a package DIR with
    pe.csl          one program; its control flow is generated from a tiny AST that is printed twice --
    pe_role.py      -- as CSL and as python, so the SAME generated program is executed here against
                       parametric.execute() before it ever goes to the machine (the check csl_tile_exec does
                       for tile kernels, done for the whole PE program)
    layout.csl      static per-source-position flooding colors (row-src{x}: w, col-src{y}: h), all PEs "pe.csl"
    run.py, build.sh, initial_store.json, desc_store.json, expected_store.json, model.json

Store layout per PE (formulaic, computed at runtime from (name, i, j)):
    matrix m: base_m + (li * lc_m + lj) * bb,  li/lj = local tile index   cyclic: (i // h, j // w)
                                                                           blocked: (i - py*rh, j - px*rw)
    landing slots: slot_base + s * bb   (slot S = scratch for drains)
Descriptor (i16, host-written, O(levels)):
    [L] then per level:  [nkeep] [nm i j slot]*nkeep  [nsub] { [nrecv nsend] [color slot]*nrecv [color kind nm i j slot]*nsend }*nsub
Protocol v1: one WAIT-all per sub-step; the level's ops run after its last sub-step (the direct completion
protocol of emit_df_unrolled: completion task -> advance_fn()).
"""
import os as _os, sys, json
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
from typing import Dict, List, Tuple
import numpy as np
import blockprog as BP, parametric as PM, tilegen, localgen
from tilegen import Aff

QBASE, MAX_Q = 2, 6
OQ_ROW, OQ_COL = 2, 3
# protocol: "v2" posts the receives of the next level's first sub-step BEFORE running this level's ops (the data is
# produced by other PEs' ops of this level, so it is in flight while we compute; landing slots are double-buffered
# by level parity); "v1" = one WAIT-all per sub-step, ops strictly after the level's last wait (A/B reference)
PROTOCOL = "v2"


# ------------------------------------------------------------------------------------------ mini AST
class N:
    def __init__(self, kind, **kw): self.kind = kind; self.__dict__.update(kw)
def For(var, lo, hi, step, body): return N("for", var=var, lo=lo, hi=hi, step=step, body=body)
def If(cond, body, else_=None): return N("if", cond=cond, body=body, else_=else_ or [])
def Set(var, expr): return N("set", var=var, expr=expr)
def Call(fn, args): return N("call", fn=fn, args=args)
def Decl(var, expr): return N("decl", var=var, expr=expr)
def Block(body): return N("block", body=body)


def _py(e: str) -> str: return e
def _csl(e: str) -> str: return e.replace("//", "/").replace(" and ", " and ").replace(" or ", " or ")


def print_py(nodes, ind=1):
    out = []
    for n in nodes:
        p = "    " * ind
        if n.kind == "for":
            out.append(f"{p}for {n.var} in range({n.lo}, {n.hi}, {n.step}):"); out += print_py(n.body, ind + 1) or [f"{p}    pass"]
        elif n.kind == "if":
            out.append(f"{p}if {n.cond}:"); out += print_py(n.body, ind + 1) or [f"{p}    pass"]
            if n.else_: out.append(f"{p}else:"); out += print_py(n.else_, ind + 1)
        elif n.kind in ("set", "decl"): out.append(f"{p}{n.var} = {n.expr}")
        elif n.kind == "call": out.append(f"{p}{n.fn}({', '.join(map(str, n.args))})")
        elif n.kind == "block": out += print_py(n.body, ind)
    return out


def print_csl(nodes, ind=1):
    out = []
    for n in nodes:
        p = "    " * ind
        if n.kind == "for":
            out.append(f"{p}{{ var {n.var}: i16 = {_csl(n.lo)};")
            out.append(f"{p}while ({n.var} < {_csl(n.hi)}) : ({n.var} += {n.step}) {{"); out += print_csl(n.body, ind + 1); out.append(f"{p}}} }}")
        elif n.kind == "if":
            out.append(f"{p}if ({_csl(n.cond)}) {{"); out += print_csl(n.body, ind + 1)
            if n.else_: out.append(f"{p}}} else {{"); out += print_csl(n.else_, ind + 1)
            out.append(f"{p}}}")
        elif n.kind == "set": out.append(f"{p}{n.var} = {_csl(n.expr)};")
        elif n.kind == "decl": out.append(f"{p}var {n.var}: i16 = {_csl(n.expr)};")
        elif n.kind == "call": out.append(f"{p}{n.fn}({', '.join(_csl(str(a)) for a in n.args)});")
        elif n.kind == "block": out.append(f"{p}{{"); out += print_csl(n.body, ind + 1); out.append(f"{p}}}")
    return out


# ------------------------------------------------------------------------------------------ the generator
BARRIER = False      # set by wc.py --role-barrier
PROFILE = False      # set by wc.py --role-profile: tsc buckets for ops vs protocol (desc parsing / posting / dispatch)


class RoleEmitter:
    def __init__(self, pp: PM.PProgram):
        self.pp = pp; P = pp.P; self.P = P
        self.names = sorted({d.blk[0] for d in P.inputs} | {x[0] for s in P.stmts for x in s.outs})
        self.name_id = {nm: i for i, nm in enumerate(self.names)}
        h, w, nb, b = pp.h, pp.w, pp.nb, pp.b; self.bb = b * b
        if pp.kind == "cyclic": self.lr, self.lc = -(-nb // h), -(-nb // w)
        else: self.lr, self.lc = pp.place.rh, pp.place.rw
        self.layers = getattr(P, "layers", {})           # name -> (c, dh, dw): 2.5D partials, column index = c*j + l
        self.base = {}; off = 0
        for nm in self.names:
            self.base[nm] = off; off += (self.layers[nm][0] if nm in self.layers else 1) * self.lr * self.lc * self.bb
        self.slot_base = off; self.scratch_unit = 2 * pp.slots; self.nslots = 2 * pp.slots + pp.max_msg; off += self.nslots * self.bb   # two halves (level parity) + scratch run
        self.sbuf = {"row": off, "col": off + pp.max_msg * self.bb}; off += 2 * pp.max_msg * self.bb                                      # message assembly buffers
        self.store_words = off
        # tile kernels: one instance per statement name (all blocks b x b)
        self.kernels = {}
        for s in P.stmts:
            if s.name in self.kernels: continue
            nargs = len(s.outs) + len([x for x in s.ins if x not in s.outs])
            self.kernels[s.name] = tilegen.instance(s.name, [(b, b)] * nargs)
        self.kid = {nm: i for i, nm in enumerate(self.kernels)}

    # ---- expressions shared by both printers (integer arithmetic only; `//` is integer division)
    def owned(self, i, j, nm=None):
        pp = self.pp
        if nm in self.layers:                       # layer l = col % c, j = col // c; home shifted by l*(dh, dw)
            c, dh, dw = self.layers[nm]
            if pp.kind == "cyclic": return f"((({i}) + (({j}) % {c}) * {dh}) % H == py and ((({j}) // {c}) + (({j}) % {c}) * {dw}) % W == px)"
            return f"(((({i}) // RH) + (({j}) % {c}) * {dh}) % H == py and (((({j}) // {c}) // RW) + (({j}) % {c}) * {dw}) % W == px)"
        if pp.kind == "cyclic": return f"(({i}) % H == py and ({j}) % W == px)"
        return f"(({i}) // RH == py and ({j}) // RW == px)"
    def offset(self, nm, i, j):
        pp = self.pp
        if nm in self.layers:
            c, dh, dw = self.layers[nm]; jj = f"(({j}) // {c})"; lay = f"(({j}) % {c})"
            if pp.kind == "cyclic": return f"({self.base[nm]} + (({lay} * {self.lr} + (({i}) // H)) * {self.lc} + ({jj} // W)) * BB)"
            return f"({self.base[nm]} + (({lay} * {self.lr} + ((({i}) + {lay} * 0) // RH) % RH) * {self.lc} + (({jj} // RW) % RW)) * BB)"
        if pp.kind == "cyclic": return f"({self.base[nm]} + ((({i}) // H) * {self.lc} + (({j}) // W)) * BB)"
        return f"({self.base[nm]} + ((({i}) - py * RH) * {self.lc} + (({j}) - px * RW)) * BB)"
    def aff(self, e, env_names=None) -> str:
        """affine string in loop vars / nb -> expression text (nb is the comptime constant NB)"""
        a = Aff.parse(e); parts = []
        for v, x in a.c.items():
            nm = {"nb": "NB", "nb_c": "NBC"}.get(v, v)
            parts.append(nm if x == 1 else f"({int(x)} * {nm})")
        if a.k or not parts: parts.append(str(int(a.k)))
        return " + ".join(parts)

    def ops_ast(self) -> List[N]:
        """the ops of level `l` for this PE: the strided owner loops of every statement"""
        P, pp = self.P, self.pp; body = []
        for s in P.stmts:
            a, c = s.level; dep = [v for v in s.vars() if a[v] != 0]
            out = s.outs[0]; er, ec = Aff.parse(out[1]), Aff.parse(out[2])
            blks = list(s.outs) + [x for x in s.ins if x not in s.outs]
            inner = []
            # the op call: outputs / owned inputs by formula, foreign inputs from the level's slot index
            args = []
            for q, x in enumerate(blks):
                i, j = self.aff(x[1]), self.aff(x[2])
                if x in s.outs: args.append(self.offset(x[0], i, j))
                else:
                    v = f"o{s.idx}_{q}"
                    inner.append(If(self.owned(i, j, x[0]), [Set(v, self.offset(x[0], i, j))], [Set(v, f"slot_off({self.name_id[x[0]]}, {i}, {j})")]))
                    args.append(v)
            inner.append(Call("tile_dispatch", [self.kid[s.name]] + args + [0] * (3 - len(args))))
            # owner guard on the output: the strided loops cover their own variables, the level-pinned and
            # constant index parts still have to be checked
            node = [If(self.owned(self.aff(out[1]), self.aff(out[2]), out[0]), inner)]
            lay = self.layers.get(out[0])                  # (c, dh, dw) for a layered output, else None
            # loops, innermost first
            for L in reversed(s.loops):
                lo, hi = self.aff(L.lo), self.aff(L.hi)
                if L.var in dep:
                    node = [If(f"{lo} <= {L.var} and {L.var} < {hi}", node)]
                elif er.coeff(L.var) == 1:
                    c0 = self.aff(er.without(L.var))
                    # layered output: the row coordinate is shifted by the layer (col % c), known once the column's
                    # bound variables are (the level pins them before the row loop runs)
                    if lay is not None:                        # layer = col % c; terms with a coefficient multiple of c vanish mod c
                        lpart = Aff({v_: x_ for v_, x_ in ec.c.items() if int(x_) % lay[0] != 0}, ec.k)
                    tgt = "py" if lay is None else f"(py + H * (NB + 2) - (({self.aff(lpart)}) % {lay[0]}) * {lay[1]})"
                    if pp.kind == "cyclic": node = [For(L.var, f"({lo}) + (({tgt} + H * (NB + 2) - ({c0}) - ({lo})) % H)", hi, "H", node)]
                    else: node = [For(L.var, f"imax({lo}, (({tgt}) % H) * RH - ({c0}))", f"imin({hi}, ((({tgt}) % H) + 1) * RH - ({c0}))", 1, node)]
                elif ec.coeff(L.var) == (1 if lay is None else lay[0]):
                    if lay is None:
                        c0 = self.aff(ec.without(L.var)); tgt = "px"; stride = "W"
                        if pp.kind == "cyclic": node = [For(L.var, f"({lo}) + (({tgt} + W * (NB + 2) - ({c0}) - ({lo})) % W)", hi, "W", node)]
                        else: node = [For(L.var, f"imax({lo}, px * RW - ({c0}))", f"imin({hi}, (px + 1) * RW - ({c0}))", 1, node)]
                    else:
                        # col = c*var + l: j = var runs with stride W over the column coordinate shifted by l*dw
                        c_, dh, dw = lay; lpart = Aff({v_: x_ for v_, x_ in ec.c.items() if v_ != L.var and int(x_) % c_ != 0}, ec.k); lexpr = f"(({self.aff(lpart)}) % {c_})"
                        tgt = f"(px + W * (NB + 2) - {lexpr} * {dw})"
                        if pp.kind == "cyclic": node = [For(L.var, f"({lo}) + (({tgt} - ({lo})) % W)", hi, "W", node)]
                        else: node = [For(L.var, f"imax({lo}, (({tgt}) % W) * RW)", f"imin({hi}, ((({tgt}) % W) + 1) * RW)", 1, node)]
                else:
                    node = [For(L.var, lo, hi, 1, node)]
            # level equation: pin the dependent variable(s) (blockprog.level_pin)
            if len(dep) == 1:
                v = dep[0]; av = int(a[v]); cv = int(c)
                pre = [Decl("t", f"LEV - ({cv})")]
                node = pre + [If(f"t >= 0 and t % {av} == 0", [Set(v, f"t // {av}")] + node)]
                node = [Decl(v, "0")] + node
            elif len(dep) == 2:
                u, v = dep if abs(a[dep[0]]) >= abs(a[dep[1]]) else (dep[1], dep[0])
                Lv = next(L for L in s.loops if L.var == v); m = int(Aff.parse(Lv.hi).k); av = int(a[v]); cv = int(c)
                assert int(a[u]) == m * av, (s.name, dep)
                pre = [Decl("t", f"LEV - ({cv})")]
                node = pre + [If(f"t >= 0 and t % {av} == 0", [Set("t", f"t // {av}"), Set(u, f"t // {m}"), Set(v, f"t % {m}")] + node)]
                node = [Decl(u, "0"), Decl(v, "0")] + node
            elif int(c) >= 0:
                node = [If(f"LEV == {int(c)}", node)]
            # the foreign-input temporaries need declarations (CSL): collect
            decls = [Decl(f"o{s.idx}_{q}", "0") for q, x in enumerate(blks) if x not in s.outs]
            body.append(Block(decls + node))          # own scope: every statement declares k / t / o*_q
        return body

    # ---- descriptor
    def descriptor(self, pe) -> List[int]:
        """[L] per level: [nkeep] [nm i j unit]*nkeep [nsub] per sub-step: [pre_mask wait_mask nrecv nsend]
           [color unit nblk q]*nrecv  { [color nblk ut] [kind nm i j unit]*nblk }*nsend      (units already parity-shifted)"""
        pp = self.pp; d = [len(pp.levels[pe])]
        color_id = lambda color: int(color.split("src")[1]) if color.startswith("row") else pp.w + int(color.split("src")[1])
        for li, L in enumerate(pp.levels[pe]):
            par = (li % 2) * pp.slots
            keeps = sorted(L.slot_of.items())
            d.append(len(keeps))
            for bk, u in keeps: d += [self.name_id[bk[0]], bk[1], bk[2], u + par]
            d.append(len(L.subs))
            for sub in L.subs:
                d += [sub.pre_mask, sub.wait_mask, len(sub.recvs), len(sub.sends)]
                for color, u, nblk, keep, q in sub.recvs: d += [color_id(color), (u + par) if keep else self.scratch_unit, nblk, q]
                free_ut = [q for q in range(QBASE, QBASE + MAX_Q) if q not in {r[4] for r in sub.recvs}]
                for color, items in sub.sends:
                    d += [color_id(color), len(items), free_ut.pop(0)]
                    for kind, bk, u in items: d += [0 if kind == "own" else 1, self.name_id[bk[0]], bk[1], bk[2], (u + par) if kind != "own" else 0]
        return d

    # ---- CSL
    def pe_csl(self, arch="hw") -> str:
        pp = self.pp; h, w, nb, b = pp.h, pp.w, pp.nb, pp.b
        fc_in = (lambda q: f".fabric_color = c_init{q}, ") if arch != "hw" else (lambda q: "")     # hw stack: colour comes from the queue binding
        fc_out = (lambda nm: f".fabric_color = {nm}, ") if arch != "hw" else (lambda nm: "")
        d = localgen.Decls("var"); kern = []
        for nm, K in self.kernels.items():
            K.base = nm; text, _ = tilegen.emit(K, tilegen.strides_of(K), d); kern.append(text.replace(f"tile_{K.name}", f"tile_{nm}"))
        dispatch = "\n".join(f"        {self.kid[nm]} => {{ tile_{nm}({', '.join(f'a{q + 2}' for q in range(len(K.args())))}); }}," for nm, K in self.kernels.items())
        ops = "\n".join(print_csl(self.ops_ast(), 1))
        qs = list(range(QBASE, QBASE + MAX_Q))
        fin = "\n".join(f"const iq{q} = @get_input_queue({q});\nvar fin{q} = @get_dsd(fabin_dsd, .{{ .extent = 1, {fc_in(q)}.input_queue = iq{q} }});" for q in qs)
        din = "\n".join(f"const din{q}_id: local_task_id = @get_local_task_id({9 + i});\ntask din{q}() void {{ done_m |= {1 << i}; if ((done_m & wait_mask) == wait_mask) {{ advance_fn(); }} }}" for i, q in enumerate(qs))
        bind_in = "\n".join(f"    @bind_local_task(din{q}, din{q}_id);" for q in qs)
        init_q = "\n".join(f"    @initialize_queue(iq{q}, .{{ .color = c_init{q} }});" for q in qs)
        send_switch = "\n".join(f"            {u} => {{ if (col_id < W) {{ @fmovs(@set_dsd_length(fout_row, @as(u16, words)), mem(off, words), .{{ .async = true, .ut_id = @get_ut_id({u}), .activate = dout_row_id }}); posted |= {1 << MAX_Q}; }} else {{ @fmovs(@set_dsd_length(fout_col, @as(u16, words)), mem(off, words), .{{ .async = true, .ut_id = @get_ut_id({u}), .activate = dout_col_id }}); posted |= {1 << (MAX_Q + 1)}; }} }}," for u in range(QBASE, QBASE + MAX_Q))
        recv_switch = "\n".join(f"            {q} => {{ input_queue_config.encode_input_queue(@as(u16, {q}), col_id, false); @fmovs(mem(off, words), @set_dsd_length(fin{q}, @as(u16, words)), .{{ .async = true, .ut_id = @get_ut_id({q}), .activate = din{q}_id }}); posted |= {1 << (q - QBASE)}; }}," for q in qs)
        return f'''// ROLE PROGRAM (generated): {pp.P.name} parametric {pp.kind} nb={nb} b={b} on {h}x{w} -- one program for every PE
param memcpy_params;
param px: i16; param py: i16;
param row_color: color; param col_color: color;
param c_init2: color; param c_init3: color; param c_init4: color; param c_init5: color; param c_init6: color; param c_init7: color;
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
const timestamp = @import_module("<time>");
const math = @import_module("<math>");
const tile_config = @import_module("<tile_config>");
const input_queue_config = tile_config.input_queue_config;

const H: i16 = {h}; const W: i16 = {w}; const NB: i16 = {nb}; const NBC: i16 = {pp.P.nb_c(nb)}; const BB: i16 = {self.bb}; const RH: i16 = {pp.place.rh}; const RW: i16 = {pp.place.rw};
const STORE_WORDS: i16 = {self.store_words}; const DESC_WORDS: i16 = {self.desc_words};
const SLOT_BASE: i16 = {self.slot_base};
var store = @zeros([STORE_WORDS]f32);
var store_ptr: [*]f32 = &store;
var desc = @zeros([DESC_WORDS]i16);
var desc_ptr: [*]i16 = &desc;
var tsc = @zeros([5]u32); var tsc_start = @zeros([3]u16); var tsc_end = @zeros([3]u16);   // [0..2] total 48-bit; [3] ops cycles; [4] protocol cycles (PROFILE)
const PROFILE: bool = {"true" if PROFILE else "false"};
var pf_a = @zeros([3]u16); var pf_b = @zeros([3]u16);
// TSC deltas use plain - and + (the appliance cslc lexer rejects the Zig wraparound operators, batch4 emitter bug 1); a kernel run is far below 2^32 cycles
fn pf_delta() u32 {{ return (@as(u32, pf_b[0]) | (@as(u32, pf_b[1]) << 16)) - (@as(u32, pf_a[0]) | (@as(u32, pf_a[1]) << 16)); }}
var tsc_ptr: [*]u32 = &tsc;
var posted: u16 = 0; var done_m: u16 = 0; var wait_mask: u16 = 0;

{fin}
const oq_row = @get_output_queue({OQ_ROW}); const oq_col = @get_output_queue({OQ_COL});
var fout_row = @get_dsd(fabout_dsd, .{{ .extent = 1, {fc_out("row_color")}.output_queue = oq_row }});
var fout_col = @get_dsd(fabout_dsd, .{{ .extent = 1, {fc_out("col_color")}.output_queue = oq_col }});
var store0 = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{1}} -> store[i] }});
fn mem(off: i16, words: i16) mem1d_dsd {{
    return @set_dsd_length(@increment_dsd_offset(store0, off, f32), @as(u16, words));
}}
{d.text()}

// ---- tile kernels (tilegen, hoisted form)
{chr(10).join(kern)}
fn tile_dispatch(a1: i16, a2: i16, a3: i16, a4: i16) void {{
    switch (a1) {{
{dispatch}
        else => {{}},
    }}
}}

// ---- runtime state of the role program
var l: i16 = 0; var L: i16 = 0; var sub: i16 = 0; var nsub: i16 = 0; var dp: i16 = 0;
var rec_base: i16 = 0; var nkeep: i16 = 0; var ops_rec_base: i16 = 0; var ops_nkeep: i16 = 0;
var nrecv_cur: i16 = 0; var nsend_cur: i16 = 0; var pre_cur: u16 = 0; var wmask_cur: u16 = 0;
var prefetched: bool = false; var hdr_read: bool = false; var recvs_posted: bool = false;
var pre_waited: bool = false;   // the pre-wait for this sub-step has been issued and completed (batch 2, 2026-11-27: without it the
                                // resume path re-waited for bits that clear_wait() had just consumed -> permanent deadlock on any real block)
const SBUF_ROW: i16 = {self.sbuf["row"]}; const SBUF_COL: i16 = {self.sbuf["col"]};
const PREFETCH: bool = {"true" if PROTOCOL == "v2" else "false"};
const BARRIER: bool = {"true" if BARRIER else "false"};   // diagnostic (2026-11-27 gemm tearing): every sub-step waits for ALL outstanding microthreads (drains included), not only its own kept receives + sends
var finished: bool = false;

var so_nm: i16 = -1; var so_i: i16 = -1; var so_j: i16 = -1; var so_off: i16 = 0;   // 1-entry cache: the ops of a level mostly reuse one foreign block
fn slot_off(nm: i16, i: i16, j: i16) i16 {{
    // the landing slot of a foreign input block at this level (nkeep records [nm i j slot] from rec_base)
    // only ops_of_level() calls this, so the index is always the one saved for the level whose ops run
    if (nm == so_nm and i == so_i and j == so_j) {{ return so_off; }}
    var r: i16 = 0;
    while (r < ops_nkeep) : (r += 1) {{
        const p = ops_rec_base + 4 * r;
        if (desc[p] == nm and desc[p + 1] == i and desc[p + 2] == j) {{ so_nm = nm; so_i = i; so_j = j; so_off = SLOT_BASE + desc[p + 3] * BB; return so_off; }}
    }}
    return SLOT_BASE + {self.scratch_unit} * BB;      // not found: scratch (the python mirror asserts instead)
}}

fn ops_of_level() void {{
    const LEV: i16 = l;                 // the level (a program loop variable may be called l)
{ops}
}}

fn post_recv(q: i16, col_id: i16, off: i16, words: i16) void {{
    // queue q is bound to colour `col_id` at runtime (`color` itself is a CSL builtin type name: hw cslc rejects shadowing it) (its previous drain, if any, was waited through pre_mask); microthread = q
    switch (q) {{
{recv_switch}
        else => {{}},
    }}
}}

fn read_sub_header() void {{
    // [pre_mask wait_mask nrecv nsend]
    pre_cur = @as(u16, desc[dp]); wmask_cur = @as(u16, desc[dp + 1]); nrecv_cur = desc[dp + 2]; nsend_cur = desc[dp + 3]; dp += 4; hdr_read = true;
}}
fn post_recvs() void {{
    // [color unit nblk q]*nrecv : one landing per MESSAGE (nblk blocks back to back)
    var k: i16 = 0;
    while (k < nrecv_cur) : (k += 1) {{ post_recv(desc[dp + 3], desc[dp], SLOT_BASE + desc[dp + 1] * BB, desc[dp + 2] * BB); dp += 4; }}
    recvs_posted = true;
}}
fn post_sends() void {{
    // per message: [color nblk ut] then [kind nm i j unit]*nblk : assembled in the row/col send buffer unless it
    // is a single home block (sent in place)
    var k: i16 = 0;
    while (k < nsend_cur) : (k += 1) {{
        const col_id = desc[dp]; const nblk = desc[dp + 1]; const ut = desc[dp + 2]; dp += 3;
        var buf: i16 = SBUF_ROW;
        if (col_id >= W) {{ buf = SBUF_COL; }}
        var src: i16 = buf;
        var t: i16 = 0;
        while (t < nblk) : (t += 1) {{
            const kind = desc[dp]; const nm = desc[dp + 1]; const i = desc[dp + 2]; const j = desc[dp + 3]; const u = desc[dp + 4]; dp += 5;
            var off: i16 = 0;
            if (kind == 0) {{ off = own_off(nm, i, j); }} else {{ off = SLOT_BASE + u * BB; }}
            if (nblk == 1) {{ src = off; }}
            else {{ @fmovs(mem(buf + t * BB, BB), mem(off, BB)); }}
        }}
        post_send(ut, col_id, src, nblk * BB);
    }}
}}

fn post_send(ut: i16, col_id: i16, off: i16, words: i16) void {{
    // microthread id must be comptime: one case per microthread
    switch (ut) {{
{send_switch}
        else => {{}},
    }}
}}
fn imax(a: i16, b: i16) i16 {{ if (a > b) {{ return a; }} return b; }}
fn imin(a: i16, b: i16) i16 {{ if (a < b) {{ return a; }} return b; }}

fn own_off(nm: i16, i: i16, j: i16) i16 {{
{self._own_off_csl()}
}}

fn begin_level() void {{
    nkeep = desc[dp]; dp += 1; rec_base = dp; dp += 4 * nkeep;
    nsub = desc[dp]; dp += 1; sub = 0;
}}

fn clear_wait() void {{ posted &= ~wait_mask; done_m &= ~wait_mask; wait_mask = 0; }}
var pf_c = @zeros([3]u16); var pf_d = @zeros([3]u16);
fn advance_fn() void {{
    if (PROFILE) {{ timestamp.get_timestamp(&pf_c); }}
    advance_body();
    if (PROFILE) {{ timestamp.get_timestamp(&pf_d); tsc[4] += (@as(u32, pf_d[0]) | (@as(u32, pf_d[1]) << 16)) - (@as(u32, pf_c[0]) | (@as(u32, pf_c[1]) << 16)); }}
}}
fn advance_body() void {{
    // state machine.  A sub-step: [pre-wait for drains whose queues it rebinds] -> post receives -> post sends ->
    // wait (kept receives + sends, WAITM).  v2: the next level's first receives are posted before this level's ops.
    if (finished) {{ return; }}
    while (true) {{
        clear_wait();
        if (sub == nsub) {{
            ops_rec_base = rec_base; ops_nkeep = nkeep;          // the slot index ops_of_level() must use
            if (l + 1 == L) {{
                so_nm = -1;
                if (PROFILE) {{ timestamp.get_timestamp(&pf_a); }}
                ops_of_level();
                if (PROFILE) {{ timestamp.get_timestamp(&pf_b); tsc[3] += pf_delta(); }}
                finished = true; finish(); return;
            }}
            begin_level();                                        // header of level l + 1
            if (PREFETCH and nsub > 0) {{
                read_sub_header();
                if ((done_m & pre_cur) == pre_cur) {{ done_m &= ~pre_cur; post_recvs(); prefetched = true; }}   // else: posted later, after the pre-wait
            }}
            so_nm = -1;
            if (PROFILE) {{ timestamp.get_timestamp(&pf_a); }}
            ops_of_level();
            if (PROFILE) {{ timestamp.get_timestamp(&pf_b); tsc[3] += pf_delta(); }}
            l += 1;
        }}
        if (sub < nsub) {{
            if (hdr_read == false) {{ read_sub_header(); }}
            if (recvs_posted == false) {{
                if (pre_waited == false and (done_m & pre_cur) != pre_cur) {{ wait_mask = pre_cur; pre_waited = true; return; }}   // resume here when the drains are done (clear_wait() will have consumed the bits: do not test them again)
                pre_waited = false; done_m &= ~pre_cur;
                post_recvs();
            }}
            post_sends();
            wait_mask = wmask_cur; hdr_read = false; recvs_posted = false; prefetched = false; pre_waited = false; sub += 1;
            if (BARRIER) {{ wait_mask = posted; }}
        }}
        if (wait_mask != 0) {{ return; }}
    }}
}}
{din}
const dout_row_id: local_task_id = @get_local_task_id(15);
task dout_row() void {{ done_m |= {1 << MAX_Q}; if ((done_m & wait_mask) == wait_mask) {{ advance_fn(); }} }}
const dout_col_id: local_task_id = @get_local_task_id(16);
task dout_col() void {{ done_m |= {1 << (MAX_Q + 1)}; if ((done_m & wait_mask) == wait_mask) {{ advance_fn(); }} }}
const step_id: local_task_id = @get_local_task_id(8);
task advance() void {{ if ((done_m & wait_mask) == wait_mask) {{ advance_fn(); }} }}

fn finish() void {{
    timestamp.get_timestamp(&tsc_end);
    var borrow: u32 = 0;
    var i: i16 = 0;
    while (i < 3) : (i += 1) {{
        const a: u32 = @as(u32, tsc_end[i]);
        const b: u32 = @as(u32, tsc_start[i]) + borrow;
        if (a >= b) {{ tsc[i] = a - b; borrow = 0; }} else {{ tsc[i] = a + 65536 - b; borrow = 1; }}
    }}
    if (PROFILE) {{ tsc[4] -= tsc[3]; }}          // the protocol bucket = advance_fn time minus the ops nested in it
    sys_mod.unblock_cmd_stream();
}}

fn f_run() void {{
    timestamp.enable_tsc();
    timestamp.get_timestamp(&tsc_start);
    posted = 0; done_m = 0; wait_mask = 0; finished = false; prefetched = false; hdr_read = false; recvs_posted = false; pre_waited = false;
    dp = 0; L = desc[dp]; dp += 1; l = 0; begin_level();
    @activate(step_id);
}}

comptime {{
    @bind_local_task(advance, step_id);
{bind_in}
    @bind_local_task(dout_row, dout_row_id);
    @bind_local_task(dout_col, dout_col_id);
{init_q}
    @initialize_queue(oq_row, .{{ .color = row_color }});
    @initialize_queue(oq_col, .{{ .color = col_color }});
    @export_symbol(store_ptr, "store");
    @export_symbol(desc_ptr, "desc");
    @export_symbol(tsc_ptr, "tsc");
    @export_symbol(f_run);
}}
'''

    def _own_off_csl(self):
        lines = []
        for nm in self.names:
            lines.append(f"    if (nm == {self.name_id[nm]}) {{ return {_csl(self.offset(nm, 'i', 'j'))}; }}")
        lines.append("    return 0;")
        return "\n".join(lines)

    # ---- python mirror of pe.csl (same AST, same descriptor, same arithmetic)
    def pe_py(self) -> str:
        ops = "\n".join(print_py(self.ops_ast(), 2))
        own = "\n".join(f"    if nm == {self.name_id[nm]}: return {self.offset(nm, 'i', 'j')}" for nm in self.names)
        pp = self.pp
        return f'''# python mirror of pe.csl (generated from the same AST): run_pe(px, py, store, desc, fabric)
import numpy as np
H, W, NB, NBC, BB, RH, RW = {pp.h}, {pp.w}, {pp.nb}, {pp.P.nb_c(pp.nb)}, {self.bb}, {pp.place.rh}, {pp.place.rw}
SLOT_BASE, NSLOTS = {self.slot_base}, {self.nslots}
SBUF_ROW, SBUF_COL, MAX_Q, QBASE = {self.sbuf["row"]}, {self.sbuf["col"]}, {MAX_Q}, {QBASE}
SCRATCH = SLOT_BASE + {self.scratch_unit} * BB      # drains land here; several may be in flight at once (nothing reads it)
PREFETCH = {PROTOCOL == "v2"}
BARRIER = {BARRIER}
HOOK = None          # check_role sets it: HOOK(kind, *args) -- "read"/"write" (off, words) of this PE's store by its program,
                     # "send_src" (regions, out bit) when a send starts reading, so the driver can detect DMA races
KERNELS = {json.dumps(list(self.kernels))}
def imax(a, b): return a if a > b else b
def imin(a, b): return a if a < b else b
def own_off(nm, i, j, px, py):
{own}
    raise KeyError(nm)

def run_pe(px, py, store, desc, fabric, kernels):
    """generator of fabric events, the same state machine as pe.csl advance_fn():
         ("post_recv", l, s, color, off)   a receive posted (data lands at the wait)
         ("send", l, s, color, data)
         ("wait", l, s)                    WAIT-all of sub-step (l, s): the driver delivers the posted receives
         ("done",)"""
    dp = 0; L = desc[dp]; dp += 1
    def tile_dispatch(kid, a2, a3, a4):
        K = kernels[KERNELS[kid]]; offs = [a2, a3, a4][:len(K.args())]
        if HOOK:
            for o in offs: HOOK("read", o, BB)
            HOOK("write", offs[0], BB)
        arrays = {{arr: store[o:o + BB].reshape(K.shapes[q]) for q, (arr, o) in enumerate(zip(K.args(), offs))}}
        import tilegen; tilegen.interpret(K, arrays)
        for arr, o in zip(K.args(), offs): store[o:o + BB] = arrays[arr].ravel()
    st = dict(dp=dp, l=0, rec_base=0, nkeep=0, nsub=0, sub=0, nrecv=0, nsend=0, ops_rec_base=0, ops_nkeep=0)
    def slot_off(nm, i, j):
        for r in range(st["ops_nkeep"]):
            p = st["ops_rec_base"] + 4 * r
            if desc[p] == nm and desc[p + 1] == i and desc[p + 2] == j: return SLOT_BASE + desc[p + 3] * BB   # (the read itself is reported by tile_dispatch)
        raise AssertionError(f"PE {{(py, px)}} level {{st['l']}}: no slot for block ({{nm}}, {{i}}, {{j}})")
    def begin_level():
        dp = st["dp"]; st["nkeep"] = desc[dp]; dp += 1; st["rec_base"] = dp; dp += 4 * st["nkeep"]
        st["nsub"] = desc[dp]; dp += 1; st["sub"] = 0; st["dp"] = dp
    def read_sub_header():
        dp = st["dp"]; st["pre"], st["wmask"], st["nrecv"], st["nsend"] = desc[dp:dp + 4]; st["dp"] = dp + 4
    def post_recvs():
        dp = st["dp"]; ev = []
        for k in range(st["nrecv"]):
            color, unit, nblk, q = desc[dp:dp + 4]; dp += 4
            ev.append(("post_recv", st["l"], st["sub"], color, SLOT_BASE + unit * BB, nblk * BB, 1 << (q - QBASE)))
        st["dp"] = dp; return ev
    def post_sends():
        dp = st["dp"]; ev = []
        for k in range(st["nsend"]):
            color, nblk, ut = desc[dp:dp + 3]; dp += 3; parts = []; regions = []
            buf = SBUF_ROW if color < W else SBUF_COL
            for t in range(nblk):
                kind, nm, i, j, u = desc[dp:dp + 5]; dp += 5
                off = own_off(nm, i, j, px, py) if kind == 0 else SLOT_BASE + u * BB
                if HOOK: HOOK("read", off, BB)
                if nblk > 1 and HOOK: HOOK("write", buf + t * BB, BB)          # @fmovs assembly into the send buffer
                parts.append(store[off:off + BB].copy()); regions.append((off, BB) if nblk == 1 else (buf + t * BB, BB))
            out_bit = 1 << MAX_Q if color < W else 1 << (MAX_Q + 1)
            if HOOK: HOOK("send_src", regions, out_bit)
            ev.append(("send", st["l"], st["sub"], color, np.concatenate(parts)))
        st["dp"] = dp; return ev
    def ops_of_level(LEV):
{ops}
    begin_level(); prefetched = False; hdr_read = False
    while True:
        if st["sub"] == st["nsub"]:
            st["ops_rec_base"], st["ops_nkeep"] = st["rec_base"], st["nkeep"]
            lvl = st["l"]
            if lvl + 1 == L: ops_of_level(lvl); break
            begin_level(); st["l"] += 1                       # header of level l + 1 (events are tagged with it)
            if PREFETCH and st["nsub"] > 0:
                read_sub_header(); hdr_read = True
                if st["pre"]: yield ("prewait", st["l"], st["sub"], st["pre"])
                for e in post_recvs(): yield e
                prefetched = True
            ops_of_level(lvl)
        if st["sub"] < st["nsub"]:
            if not hdr_read: read_sub_header()
            if not prefetched:
                if st["pre"]: yield ("prewait", st["l"], st["sub"], st["pre"])     # drains whose queues this sub-step rebinds
                for e in post_recvs(): yield e
            prefetched = False; hdr_read = False
            for e in post_sends(): yield e
            yield ("wait", st["l"], st["sub"], st["wmask"] if not BARRIER else -1); st["sub"] += 1
    yield ("done",)
'''

    @property
    def desc_words(self):
        return max(len(self.descriptor(pe)) for pe in self.pp.levels)

    # ---- layout
    def layout_csl(self) -> str:
        pp = self.pp; h, w = pp.h, pp.w; ncol = h + w
        assert ncol <= 21, "per-source colors: h + w <= 21"
        lines = [f"// generated: ROLE PROGRAM {pp.P.name} parametric {pp.kind} nb={pp.nb} b={pp.b}", f"const width: i16 = {w};", f"const height: i16 = {h};"]
        lines += [f"const c{i}: color = @get_color({i});" for i in range(ncol)]
        lines.append('const memcpy = @import_module("<memcpy/get_params>", .{ .width = width, .height = height });')
        lines.append("layout {"); lines.append("  @set_rectangle(width, height);")
        for y in range(h):
            for x in range(w):
                init = ", ".join(f".c_init{q} = c{(q - QBASE) % ncol}" for q in range(QBASE, QBASE + MAX_Q))
                lines.append(f'  @set_tile_code({x}, {y}, "pe.csl", .{{ .memcpy_params = memcpy.get_params({x}), .px = {x}, .py = {y}, .row_color = c{x}, .col_color = c{w + y}, {init} }});')
                for c in range(w):                                   # row-src c
                    if x == c: rx, tx = ["RAMP"], (["EAST"] if x < w - 1 else []) + (["WEST"] if x > 0 else [])
                    elif x < c: rx, tx = ["EAST"], ["RAMP"] + (["WEST"] if x > 0 else [])
                    else: rx, tx = ["WEST"], ["RAMP"] + (["EAST"] if x < w - 1 else [])
                    lines.append(f"  @set_color_config({x}, {y}, c{c}, .{{ .routes = .{{ .rx = .{{{', '.join(rx)}}}, .tx = .{{{', '.join(tx)}}} }} }});")
                for c in range(h):                                   # col-src c
                    if y == c: rx, tx = ["RAMP"], (["SOUTH"] if y < h - 1 else []) + (["NORTH"] if y > 0 else [])
                    elif y < c: rx, tx = ["SOUTH"], ["RAMP"] + (["NORTH"] if y > 0 else [])
                    else: rx, tx = ["NORTH"], ["RAMP"] + (["SOUTH"] if y < h - 1 else [])
                    lines.append(f"  @set_color_config({x}, {y}, c{w + c}, .{{ .routes = .{{ .rx = .{{{', '.join(rx)}}}, .tx = .{{{', '.join(tx)}}} }} }});")
        lines += ['  @export_name("store", [*]f32, true);', '  @export_name("desc", [*]i16, true);', '  @export_name("tsc", [*]u32, true);', '  @export_name("f_run", fn()void);', "}"]
        return "\n".join(lines) + "\n"

    def run_py(self) -> str:
        pp = self.pp
        return f'''"""host for the role program: store (f32) + desc (i16) per PE, run, compare expected blocks"""
import json, argparse, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="out"); ap.add_argument("--cmaddr", default=None)
args = ap.parse_args()
h, w, STORE, DESC = {pp.h}, {pp.w}, {self.store_words}, {self.desc_words}
init = json.load(open("initial_store.json")); desc = json.load(open("desc_store.json")); expect = json.load(open("expected_store.json"))
runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
S_sym = runner.get_id("store"); D_sym = runner.get_id("desc"); T_sym = runner.get_id("tsc")
runner.load(); runner.run()
buf = np.zeros((h, w, STORE), np.float32)
for key, vals in init.items():
    y, x = map(int, key.split(",")); v = np.array(vals, np.float32); buf[y, x, :len(v)] = v
runner.memcpy_h2d(S_sym, buf.ravel(), 0, 0, w, h, STORE, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
dbuf = np.zeros((h, w, DESC), np.int16)
for key, vals in desc.items():
    y, x = map(int, key.split(",")); v = np.array(vals, np.int16); dbuf[y, x, :len(v)] = v
runner.memcpy_h2d(D_sym, dbuf.ravel().view(np.uint16).astype(np.uint32), 0, 0, w, h, DESC, streaming=False, data_type=MemcpyDataType.MEMCPY_16BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.launch("f_run", nonblock=False)
out = np.zeros(h * w * STORE, np.float32)
runner.memcpy_d2h(out, S_sym, 0, 0, w, h, STORE, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
T = np.zeros(h * w * 5, np.uint32)
runner.memcpy_d2h(T, T_sym, 0, 0, w, h, 5, streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR, nonblock=False)
runner.stop()
out = out.reshape(h, w, STORE); T = T.reshape(h, w, 5)
np.save("store_device.npy", out)
err = 0.0
for key, blocks in expect.items():
    y, x = map(int, key.split(","))
    for name, (off, vals) in blocks.items():
        got = out[y, x, off:off + len(vals)]; want = np.array(vals, np.float32)
        err = max(err, float(np.abs(got - want).max()))
cycles = T[:, :, 0].astype(np.uint64) | (T[:, :, 1].astype(np.uint64) << 16) | (T[:, :, 2].astype(np.uint64) << 32)
print("max abs error over expected blocks:", err)
print("cycles: max", int(cycles.max()), "min", int(cycles.min()), "| model:", json.load(open("model.json")).get("predicted_cycles"))
if T.shape[2] >= 5 and T[:, :, 3].max() > 0:
    ops, proto = T[:, :, 3].astype(np.int64), T[:, :, 4].astype(np.int64); idle = cycles.astype(np.int64) - ops - proto
    print("profile per PE (cycles): ops max", int(ops.max()), "mean", int(ops.mean()), "| protocol (desc parse / post / dispatch) max", int(proto.max()), "mean", int(proto.mean()), "| idle (waiting) max", int(idle.max()), "mean", int(idle.mean()))
'''

    # ---- package
    def write(self, out: str, mats, arch="hw"):
        pp = self.pp; os.makedirs(out, exist_ok=True)
        open(f"{out}/pe.csl", "w").write(self.pe_csl(arch)); open(f"{out}/layout.csl", "w").write(self.layout_csl())
        open(f"{out}/pe_role.py", "w").write(self.pe_py()); open(f"{out}/run.py", "w").write(self.run_py())
        fab = f"--fabric-dims={pp.w + 7},{pp.h + 2} --fabric-offsets=4,1"
        if arch == "hw": open(f"{out}/HW_DIALECT", "w").write("")
        open(f"{out}/build.sh", "w").write(f"#!/bin/bash\nset -e\ncslc ./layout.csl --arch wse3 {fab} --memcpy --channels=1 -o out\ncs_python run.py --name out\n")
        g = pp.P.instantiate(pp.nb, pp.b)
        init = {}; desc = {}
        for pe in pp.levels:
            arr = np.zeros(self.store_words, np.float32)
            for bk in g.inputs:
                if pp.place(bk) == pe:
                    off = eval(self.offset(bk[0], bk[1], bk[2]).replace("//", "//"), {}, {"H": pp.h, "W": pp.w, "RH": pp.place.rh, "RW": pp.place.rw, "BB": self.bb, "px": pe[1], "py": pe[0]})
                    arr[off:off + self.bb] = np.asarray(mats[bk[0]](bk[1], bk[2]), np.float32).ravel()
            init[f"{pe[0]},{pe[1]}"] = arr.tolist(); desc[f"{pe[0]},{pe[1]}"] = self.descriptor(pe)
        json.dump(init, open(f"{out}/initial_store.json", "w")); json.dump(desc, open(f"{out}/desc_store.json", "w"))
        # expected: the role program's own numpy execution (validated against the unrolled schedule in parametric.py)
        val = PM.execute(pp, mats); final = g.final_blocks(); expect = {}
        for bk, v in val.items():
            if bk not in final: continue
            pe = pp.place(bk)
            off = eval(self.offset(bk[0], bk[1], bk[2]), {}, {"H": pp.h, "W": pp.w, "RH": pp.place.rh, "RW": pp.place.rw, "BB": self.bb, "px": pe[1], "py": pe[0]})
            expect.setdefault(f"{pe[0]},{pe[1]}", {})[f"{bk[0]}_{bk[1]}_{bk[2]}"] = [int(off), v.ravel().tolist()]
        json.dump(expect, open(f"{out}/expected_store.json", "w"))
        # cost: the role program runs the SAME schedule as blockdag.schedule (blockprog.py checks that), so the DAG
        # cost model prices it directly; the protocol-specific part (one WAIT per sub-step, drains) is reported as
        # counts so the role SEG constant can be fitted from the hardware run
        import blockdag as BD, cost_dag as CD
        S = BD.schedule(g, pp.h, pp.w, pp.place.home, pp.b); BD.tiles_for(S, list(self.kernels), pp.b)
        calib2 = CD.simulate(S, 5, 0.5, 5, relay=False, HOP_PT=1, contention=True, SEG=40)
        lean = CD.simulate(S, 10, 1, 30, relay=False, HOP_PT=5, contention=True)
        subs = max(sum(len(L.subs) for L in pp.levels[pe]) for pe in pp.levels)
        drains = max(sum(sum(1 for r in sub.recvs if not r[3]) for L in pp.levels[pe] for sub in L.subs) for pe in pp.levels)
        kept = max(sum(sum(1 for r in sub.recvs if r[3]) for L in pp.levels[pe] for sub in L.subs) for pe in pp.levels)
        json.dump({"predicted_cycles": round(calib2), "dag_calib2": round(calib2), "dag_lean": round(lean), "protocol": PROTOCOL,
                   "note": "role program (one pe.csl, params px/py, per-level descriptors). predicted = cost_dag calibration_v2 on the equivalent unrolled schedule; role-specific overhead = sub-steps x SEG_role + drains (to fit)",
                   "store_words": self.store_words, "desc_words": self.desc_words, "levels": len(pp.levels[(0, 0)]), "substeps_max_pe": subs,
                   "drains_max_pe": drains, "kept_receives_max_pe": kept, "steps_unrolled": len(S.steps)}, open(f"{out}/model.json", "w"), indent=1)
        open(f"{out}/README.md", "w").write(f"# role program {pp.P.name} {pp.kind} nb={pp.nb} b={pp.b} {pp.h}x{pp.w}\n\none pe.csl for all PEs (params px, py); desc = per-level descriptor ({self.desc_words} i16 words max); store {self.store_words} f32 words.\n`bash build.sh` builds and runs; `python compiler/check_role.py DIR` executes pe_role.py (the python print of the same program) against expected_store.json.\n")
        return init, desc, expect


import os
def build(alg: str, nb: int, h: int, w: int, kind: str, b: int, out: str, arch="hw", layers: int = 1, tree: str = "binary", shift=(0, 2)):
    if layers > 1:
        assert alg == "chol", "layered symbolic programs: chol only for now"
        import layering as LY
        P = BP.chol_layered_program(layers, LY.tree_family(tree, layers), shift); P.fit_levels(nbs=(2 * layers, 3 * layers, 4 * layers))
    else:
        P = BP.PROGRAMS[alg](); P.fit_levels()
    pp = PM.lower(P, nb, h, w, kind, b)
    mats = PM._mats(alg, nb * b, b, np.random.default_rng(0))
    em = RoleEmitter(pp); em.write(out, mats, arch)
    return em


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--alg", default="chol"); ap.add_argument("--nb", type=int, default=8); ap.add_argument("--grid", default="4x4")
    ap.add_argument("--place", default="cyclic"); ap.add_argument("--b", type=int, default=8); ap.add_argument("--arch", default="hw"); ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="v2", choices=["v1", "v2"])
    ap.add_argument("--layers", type=int, default=1); ap.add_argument("--tree", default="binary"); ap.add_argument("--shift", default="0,2")
    a = ap.parse_args(); h, w = map(int, a.grid.split("x")); PROTOCOL = a.protocol
    em = build(a.alg, a.nb, h, w, a.place, a.b, a.out, a.arch, a.layers, a.tree, tuple(int(x) for x in a.shift.split(",")))
    print(f"role program written to {a.out}: pe.csl {len(em.pe_csl().splitlines())} lines, layout {h}x{w}, desc <= {em.desc_words} words/PE, store {em.store_words} words/PE")
