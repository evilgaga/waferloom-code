import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Lean carrier for dataflow schedules: the same per-PE instruction tables that drive the interpreter are compiled
into STRAIGHT-LINE CSL -- one code file per PE class (identical table + store map + queue map), segments between
WAITs become functions, every send/receive has literal queue/microthread ids, every compute is a direct call.
Only one dispatch per segment remains (a switch on the segment index in the completion check), instead of one
per instruction.  Measured motivation (CS-3, 2026-11-11): the interpreter's per-invocation floor is ~1,650 cycles
vs ~215 for hand-written code; the unrolled GEMV carrier brought it to ~390."""
import os, json, re, sys
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import emit_interp

# Segment-boundary protocol (2026-11-25):
#   "direct": the completion task of a queue checks the pending segment's mask itself and calls the dispatcher as a
#             FUNCTION (no second task activation); a segment whose wait is already satisfied calls the next segment
#             directly (bounded chain, CHAIN_MAX deep, then one activation to unwind the stack).  The static call
#             graph stays acyclic (seg_k -> seg_{k+1} only; loop-back and unwinding go through the step task).
#   "task":   batch-1 v2 form -- completion task -> @activate(step) -> advance task -> switch -> seg_k.
PROTOCOL = "direct"
CHAIN_MAX = 8


def emit(h, w, f, tables, stores, qmaps, outdir, title, arch="wse3-sim-1.4", matvec_dims=None, dtype="f32", stencil_dims=None, transpose_b=None, tiles=None):
    # 1. the interpreter emission gives the preamble (kernels, DSDs, queues, completion tasks, host, layout)
    info = emit_interp.emit(h, w, f, tables, stores, qmaps, outdir, title, arch=arch, matvec_dims=matvec_dims, dtype=dtype, stencil_dims=stencil_dims, transpose_b=transpose_b, tiles=tiles)
    base = open(f"{outdir}/pe.csl").read()
    QS = list(range(emit_interp.QBASE, emit_interp.QBASE + emit_interp.MAX_Q))
    MAX_Q = emit_interp.MAX_Q
    MOV = "@mov16" if dtype == "f16" else "@fmovs"; ADDOP = "@faddh" if dtype == "f16" else "@fadds"
    T = dtype
    # 2. classes of PEs by (table, queue map)
    classes = {}
    for pe, tab in tables.items():
        key = (json.dumps(tab), json.dumps({"iq": qmaps[pe].iq, "oq": qmaps[pe].oq, "initial": qmaps[pe].initial}, sort_keys=True))
        classes.setdefault(key, []).append(pe)
    class_of = {}
    for ci, (key, pes) in enumerate(classes.items()):
        for pe in pes: class_of[pe] = ci
    # 3. straight-line program per class
    def gen_class(tab):
        # a segment ends at a WAIT (wait for everything posted) or a WAITM mask (wait only for those bits:
        # the other transfers stay in flight across the segment boundary -- compute/communication overlap)
        segs, cur, ends = [], [], []
        for row in tab:
            if row[0] == emit_interp.OP["WAIT"]:
                segs.append(cur); ends.append(None); cur = []
            elif row[0] == emit_interp.OP["WAITM"]:
                segs.append(cur); ends.append(int(row[1])); cur = []
            else:
                cur.append(row)
        segs.append(cur); ends.append(None)
        fns = []
        loop_seg = next((si for si, seg in enumerate(segs) if any(r[0] == 20 for r in seg)), None)
        for si, seg in enumerate(segs):
            body = []; ended = False
            for row in seg:
                ut = row[4] if row[0] in (5, 6, 28) else (row[5] if row[0] == 29 else (row[6] if row[0] in (38, 39) else 0))   # microthread id assigned by the table
                op, a1, a2, a3, a4, a5, a6, a7 = row
                if op == 18: body.append(f"halo({a1}, {a2}, {a3}, {a4}, {a5});")
                elif op == 19: body.append(f"stencil({a1}, {a2}, {a3}, {a4}, {a5}, {a6});")
                elif op == 22: body.append(f"transpose({a1}, {a2});")
                elif op == 23: body.append(f"halo_ew({a1}, {a2}, {a3});")
                elif op == 24: body.append(f"halo_ns({a1}, {a2}, {a3}, {a4}, {a5});")
                elif op == 25: body.append(f"stencil9({a1}, {a2}, {a3}, {a4}, {a5}, {a6});")
                elif op == 26: body.append(f"tile_dispatch({a1}, {a2}, {a3}, {a4}, {a5}, {a6}, {a7});")
                elif op == 40: body.append(f"{emit_interp.STMT_KERNELS[a1].name}({a2}, {a3}, {a4}, {a5}, {a6});")
                elif op == 20: pass                                              # marker: this segment is the loop head
                elif op == 21: body.append(f"iter += 1; if (iter < {a1}) {{ seg_next = {loop_seg}; wait_mask = posted; if ((done_m & wait_mask) == wait_mask) {{ @activate(step_id); }} return; }}")
                elif op == 1: body.append(f"gemm_add({a1}, {a2}, {a3});")
                elif op == 10: body.append(f"gemm_sub({a1}, {a2}, {a3});")
                elif op == 11: body.append(f"gemmnt({a1}, {a2}, {a3});")
                elif op == 2: body.append(f"trsm({a1}, {a2}, {a3});")
                elif op == 12: body.append(f"trsmrt({a1}, {a2}, {a3});")
                elif op == 3: body.append(f"chol({a1}, {a2});")
                elif op == 14: body.append(f"matvec({a1}, {a2}, {a3});")
                elif op in (30, 32, 34, 36): body.append(f"spmv_{ {30: 'csr', 32: 'coo', 34: 'ell', 36: 'dia'}[op] }({a1}, {a2}, {a3});")
                elif op in (31, 33, 35, 37): body.append(f"spmm_{ {31: 'csr', 33: 'coo', 35: 'ell', 37: 'dia'}[op] }({a1}, {a2}, {a3}, {a4});")
                elif op == 15: body.append(f"pivot({a1}, {a2}, {a3}, {a4});")
                elif op == 16: body.append(f"scale({a1}, {a2}, {a3}, {a4});")
                elif op == 17: body.append(f"ger({a1}, {a2}, {a3});")
                elif op == 4: body.append(f"{{ var d = mem({a1}, {a3}); var s = mem({a2}, {a3}); {ADDOP}(d, d, s); }}")   # var, never const: the hw backend mis-handles const-bound derived DSDs (batch-1 v2: every landed-GEMV package with an ADD failed, every RECVADD package passed)
                elif op == 5:
                    q = a1; i = QS.index(q)
                    body.append(f"posted |= {1 << (MAX_Q + i)}; {MOV}(@set_dsd_length(fout{q}, {a3}), mem({a2}, {a3}), .{{ .async = true, .ut_id = @get_ut_id({ut}), .activate = dout{q}_id }});")
                elif op == 6:
                    q = a1; i = QS.index(q)
                    body.append(f"posted |= {1 << i}; {MOV}(mem({a2}, {a3}), @set_dsd_length(fin{q}, {a3}), .{{ .async = true, .ut_id = @get_ut_id({ut}), .activate = din{q}_id }});")
                elif op in (38, 39):                                             # send / land a 2-D view of a block (halo column / row); a7 != 0: a bundle view of nf frames
                    q = a1; i = QS.index(q); nf, fs = (a7 // 65536, a7 % 65536) if a7 else (1, 0)
                    vname = f"view_{nf}x{a3}x{a4}_s{fs}_{a5}" if nf > 1 else f"view_{a3}x{a4}_s{a5}"; words = a3 * a4 * nf
                    if op == 38: body.append(f"posted |= {1 << (MAX_Q + i)}; {MOV}(@set_dsd_length(fout{q}, {words}), @increment_dsd_offset({vname}, {a2}, f32), .{{ .async = true, .ut_id = @get_ut_id({ut}), .activate = dout{q}_id }});")
                    else: body.append(f"posted |= {1 << i}; {MOV}(@increment_dsd_offset({vname}, {a2}, f32), @set_dsd_length(fin{q}, {words}), .{{ .async = true, .ut_id = @get_ut_id({ut}), .activate = din{q}_id }});")
                elif op == 43:                                                   # blocking Y += stream (SYNC_FUSED)
                    body.append(f"{ADDOP}(mem({a2}, {a3}), mem({a2}, {a3}), @set_dsd_length(fin{a1}, {a3}));")
                elif op == 44:                                                   # blocking out stream = in stream + Y
                    body.append(f"{ADDOP}(@set_dsd_length(fout{a2}, {a4}), @set_dsd_length(fin{a1}, {a4}), mem({a3}, {a4}));")
                elif op == 41:                                                   # blocking receive (SYNC_RECV): no microthread, no task
                    body.append(f"{MOV}(mem({a2}, {a3}), @set_dsd_length(fin{a1}, {a3}));")
                elif op == 42:
                    nf, fs = (a7 // 65536, a7 % 65536) if a7 else (1, 0)
                    vname = f"view_{nf}x{a3}x{a4}_s{fs}_{a5}" if nf > 1 else f"view_{a3}x{a4}_s{a5}"
                    body.append(f"{MOV}(@increment_dsd_offset({vname}, {a2}, f32), @set_dsd_length(fin{a1}, {a3 * a4 * nf}));")
                elif op == 28:                                                   # Y += stream (no landing)
                    q = a1; i = QS.index(q)
                    body.append(f"posted |= {1 << i}; {ADDOP}(mem({a2}, {a3}), mem({a2}, {a3}), @set_dsd_length(fin{q}, {a3}), .{{ .async = true, .ut_id = @get_ut_id({ut}), .activate = din{q}_id }});")
                elif op == 29:                                                   # out stream = in stream + Y
                    qi, qo = a1, a2; i = QS.index(qi)
                    body.append(f"posted |= {1 << i}; {ADDOP}(@set_dsd_length(fout{qo}, {a4}), @set_dsd_length(fin{qi}, {a4}), mem({a3}, {a4}), .{{ .async = true, .ut_id = @get_ut_id({ut}), .activate = din{qi}_id }});")
                elif op == 7: body.append(f"@mov32(fctl{a1}, ADV_WAVELET);")
                elif op == 13: body.append(f"input_queue_config.encode_input_queue(@as(u16, {a1}), @as(i16, {a2}), false);")
                elif op == 9: body.append("seg_next = -1; finish(); return;"); ended = True   # -1: stale activations do nothing
            # after the segment: wait_mask = what the next segment needs (everything posted for a WAIT, the WAITM
            # mask otherwise); if it is already satisfied fall through immediately
            if not ended:
                wm = "posted" if ends[si] is None else str(ends[si])
                if PROTOCOL == "direct" and si + 1 < len(segs):
                    body.append(f"seg_next = {si + 1}; wait_mask = {wm}; if ((done_m & wait_mask) == wait_mask) {{ if (depth < {CHAIN_MAX}) {{ depth += 1; clear_wait(); seg_{si + 1}(); }} else {{ @activate(step_id); }} }}")
                else:
                    body.append(f"seg_next = {si + 1}; wait_mask = {wm}; if ((done_m & wait_mask) == wait_mask) {{ @activate(step_id); }}")
            fns.append(f"fn seg_{si}() void {{\n    " + "\n    ".join(body) + "\n}")
        if PROTOCOL == "direct": fns.reverse()          # callee before caller (seg_{k+1} is defined before seg_k)
        dispatch = "\n".join(f"        {si} => {{ seg_{si}(); }}," for si in range(len(segs)))
        if PROTOCOL == "direct":
            runner = f'''var seg_next: i16 = 0;
var iter: i16 = 0;
var wait_mask: u16 = 0;
var depth: i16 = 0;
fn clear_wait() void {{ posted &= ~wait_mask; done_m &= ~wait_mask; wait_mask = 0; }}
fn advance_fn() void {{
    // called from a completion task once the pending segment's mask is satisfied, or from the step task
    clear_wait(); depth = 0;
    const s = seg_next;
    switch (s) {{
{dispatch}
        else => {{}},
    }}
}}
task advance() void {{
    if ((done_m & wait_mask) != wait_mask) {{ return; }}
    advance_fn();
}}
'''
        else:
            runner = f'''var seg_next: i16 = 0;
var iter: i16 = 0;
var wait_mask: u16 = 0;
task advance() void {{
    // completion check (idempotent): the ops the next segment waits for (wait_mask) must be done;
    // the other posted ops keep running across the segment boundary
    if ((done_m & wait_mask) != wait_mask) {{ return; }}
    posted &= ~wait_mask; done_m &= ~wait_mask; wait_mask = 0;
    const s = seg_next;
    switch (s) {{
{dispatch}
        else => {{}},
    }}
}}
'''
        runner += f'''

fn f_run() void {{
    timestamp.enable_tsc();
    timestamp.get_timestamp(&tsc_start);
    posted = 0; done_m = 0; seg_next = 0; iter = 0; wait_mask = 0;
    @activate(step_id);
}}'''
        if PROTOCOL == "direct": runner = runner.replace("iter = 0; wait_mask = 0;", "iter = 0; wait_mask = 0; depth = 0;")
        return "\n\n".join(fns) + "\n\n" + runner
    # 4. write one pe file per class: preamble (everything before `task interp`) + straight-line code + comptime
    pre_end = base.index("task interp() void {")
    post_start = base.index("comptime {")
    preamble = base[:pre_end]; comptime = base[post_start:].replace("@bind_local_task(interp, step_id);", "@bind_local_task(advance, step_id);")
    if PROTOCOL == "direct":          # completion tasks dispatch themselves instead of activating the step task
        preamble = re.sub(r"(task d(?:in|out)\d+\(\) void \{ done_m \|= \d+;) @activate\(step_id\); \}", r"\1 if ((done_m & wait_mask) == wait_mask) { advance_fn(); } }", preamble)
    preamble = re.sub(r"param prog: \[\d+\]i16;\n", "", preamble)
    preamble = re.sub(r"const PROG_LEN: i16 = \d+;\n", "", preamble)
    preamble = preamble.replace("var pc: i16 = 0;\n", "").replace("var loop_pc: i16 = 0;\nvar iter: i16 = 0;\n", "")
    for ci, (key, pes) in enumerate(classes.items()):
        tab = tables[pes[0]]
        code = preamble + "// ---- straight-line program of PE class %d (%d PEs) ----\n" % (ci, len(pes)) + gen_class(tab) + "\n\n" + comptime
        open(f"{outdir}/pe_class{ci}.csl", "w").write(code)
    # 5. layout: point each PE at its class file, drop the prog params/export
    lay = open(f"{outdir}/layout.csl").read()
    lines = []
    for line in lay.splitlines():
        m = re.match(r'  @set_tile_code\((\d+), (\d+), "pe\.csl", \.\{ (.*) \}\);', line)
        if m:
            x, y = int(m.group(1)), int(m.group(2)); params = m.group(3)
            params = re.sub(r"\.prog = PROG_\d+_\d+, ", "", params)
            lines.append(f'  @set_tile_code({x}, {y}, "pe_class{class_of[(y, x)]}.csl", .{{ {params} }});')
        elif '@export_name("prog"' in line or line.startswith("const PROG_") or line.startswith("const PROG_LEN"):
            continue
        else:
            lines.append(line)
    open(f"{outdir}/layout.csl", "w").write("\n".join(lines) + "\n")
    try: os.remove(f"{outdir}/pe.csl")                       # the interpreter template is not part of the lean package
    except OSError:                                             # (deletion may be forbidden, e.g. a sandboxed shell)
        os.replace(f"{outdir}/pe.csl", f"{outdir}/_pe_interp_template.unused")
    info["classes"] = len(classes)
    return info
