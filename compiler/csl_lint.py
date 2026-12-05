import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Static lint of generated CSL against the hardware facts learned on the SDK runs.  Run on every
output before shipping; it catches what the numpy executors cannot (they check the schedule, not
the CSL).  Rules:
  L1 local task IDs used must be in 8..20 (21-23, 27-30 reserved by memcpy; 24-26 disputed)
  L2 no runtime value inside an async op-setting struct (.ut_id = @get_ut_id(<var>))
  L3 no `: comptime_struct` annotation on params, no @rpc line (2026-05 hardware stack)
  L4 colors used must be < the target's routable budget; queues in 2..7; uts in 2..7
  L5 every route has one rx direction (wse3); switch positions use bare single rx directions
  L9 (batch5, 2026-12-01) DSR estimate <= DSR_BUDGET (16): the hw backend keeps a function's DSD variables in DSRs,
     a mem1d_dsd costs DSR_MEM1D (1) and a mem4d_dsd DSR_MEM4D (4).  Two accounts: a tile kernel's function-level DSD
     variables (slots + the file-level bases it derives from); and the transfers in flight across the segment
     functions of the unrolled carrier (posted and not yet in a wait mask), each costing its memory DSD + 1 (fabric).
     Calibration: pe_bench v2 outer product 4 mem4d fail; official 25-pt stencil 2 mem4d + 1 fabin link; batch5 A
     3-4 mem4d in one @fmacs fail, 4 rectangular halo views in flight fail; stencil5 17 mem1d link
  L10 per-PE memory estimate <= MEM_BUDGET: data (store + @zeros arrays + param arrays) + code (statement lines x
     TEXT_BYTES_PER_LINE); W10 above MEM_WARN
  L12 no Zig wraparound operators (-% +%): the appliance cslc lexer rejects them
  L14 (2026-12-03) at most one mem4d halo-view DSD per file (SS<=16 on the SDK 2.10 compiler)
  L13 (2026-12-03) every array a DSD's tensor_access reads (`-> name[`) is declared in the file (batch8 on CS-3: the
     tile scratch `tile_tmp` was pruned from five packages and cslc stopped at "use of undeclared identifier")
"""
import re, sys, glob, os

DSR_BUDGET = 16
DSR_WARN = 14
DSR_MEM1D, DSR_MEM4D = 1, 4
MAX_MEM4D = 3              # mem4d objects live in one function or in flight at once
# per-PE memory model (batch4 calibration, 2026-12-01): data (store + arrays + param arrays) + code (statement lines x
# TEXT_BYTES_PER_LINE).  Linked on CS-3: chol n=128 unrolled 11.8 KB data + 247 lines, spmm N=32 18.5 KB + 225 lines.
# Failed: gemm n=128 unrolled 17 KB + 507 lines (.bss), stmt_sddmm 34.9 KB + 235 lines (.text relocation), spgemm 45.5 KB.
# With 56 B per line the failures sit above 44 KB and the links below 31 KB.  The ring/seg and mirror_band failures are
# NOT explained by this estimate (chol_8x8_64_seg: 4.7 KB + 213 lines); they wait for the linker's size report.
MEM_BUDGET = 44 * 1024
MEM_WARN = 34 * 1024
TEXT_BYTES_PER_LINE = 56
CSL_BUILTIN_TYPES = {"color", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "f16", "f32", "comptime_int", "comptime_float", "comptime_string", "comptime_struct", "mem1d_dsd", "mem4d_dsd", "fabin_dsd", "fabout_dsd", "data_task_id", "local_task_id", "control_task_id", "input_queue", "output_queue", "dsr", "type", "void", "anytype"}


def lint_dir(d, color_budget=21, hw=None):
    if hw is None:
        hw = os.path.exists(os.path.join(d, "HW_DIALECT"))
    problems = []
    for f in glob.glob(os.path.join(d, "*.csl")):
        txt = open(f).read(); name = os.path.basename(f)
        for m in re.finditer(r"@get_local_task_id\((\d+)\)", txt):
            tid = int(m.group(1))
            if not (8 <= tid <= 20): problems.append(f"{name}: L1 task id {tid} outside 8..20")
        for m in re.finditer(r"\.ut_id = @get_ut_id\(([^)]*)\)", txt):
            arg = m.group(1).strip()
            if not arg.isdigit(): problems.append(f"{name}: L2 runtime ut_id '{arg}' in an op-setting struct")
            elif not (2 <= int(arg) <= 7): problems.append(f"{name}: L4 ut {arg} outside 2..7")
        if ": comptime_struct" in txt: problems.append(f"{name}: L3 comptime_struct annotation")
        if "{{" in txt or "}}" in txt: problems.append(f"{name}: L6 double braces (f-string escape leaked)")
        if hw and ".fabric_color" in txt: problems.append(f"{name}: L7 fabric_color on a DSD (deprecated on the hardware stack)")
        if "@rpc(" in txt: problems.append(f"{name}: L3 @rpc line")
        # L8 (role_chol_1x2_16 on CS-3, 2026-11-26): the hardware cslc rejects a declaration whose name is a builtin
        # type ("declaration shadows builtin type"); the simulator accepted it.  Any var/const/param/fn parameter.
        for m in re.finditer(r"\b(?:var|const|param)\s+(\w+)\s*[:=]|[(,]\s*(\w+)\s*:\s*(?:i16|u16|i32|u32|f32|f16|bool)\b", txt):
            ident = m.group(1) or m.group(2)
            if ident in CSL_BUILTIN_TYPES: problems.append(f"{name}: L8 identifier '{ident}' shadows a CSL builtin type")
        for m in re.finditer(r"@get_(input|output)_queue\((\d+)\)", txt):
            if not (2 <= int(m.group(2)) <= 7): problems.append(f"{name}: L4 queue {m.group(2)} outside 2..7")
        for m in re.finditer(r"@get_color\((\d+)\)", txt):
            if int(m.group(1)) >= color_budget: problems.append(f"{name}: L4 color {m.group(1)} >= budget {color_budget}")
        for m in re.finditer(r"\.routes = \.\{ \.rx = \.\{([A-Z, ]*)\}", txt):
            if len([d for d in m.group(1).split(",") if d.strip()]) > 1: problems.append(f"{name}: L5 multi-rx route")
        for m in re.finditer(r"\.pos\d = \.\{ \.rx = (\.\{[^}]*\}|[A-Z]+)", txt):
            if m.group(1).startswith(".{") and "," in m.group(1): problems.append(f"{name}: L5 multi-rx switch position")
        problems += resource_lint(txt, name, d)
    problems = sorted(set(problems))
    WARNINGS[d] = [x for x in problems if ": W" in x]
    return [x for x in problems if ": W" not in x]

WARNINGS = {}          # dir -> the W-level lines of the last lint (printed, never counted as problems)


def _functions(txt):
    out = []; lines = txt.split("\n"); i = 0; n = len(lines)
    while i < n:
        m = re.match(r"\s*fn\s+([A-Za-z_][A-Za-z_0-9]*)\s*\(", lines[i])
        if m:
            depth = 0; j = i; started = False
            while j < n:
                depth += lines[j].count("{") - lines[j].count("}")
                if "{" in lines[j]: started = True
                if started and depth == 0: break
                j += 1
            out.append((m.group(1), lines[i:j + 1])); i = j + 1
        else: i += 1
    return out


def resource_lint(txt, name, d):
    """L9 DSR estimate per function, L10 memory estimate per PE, L12 wraparound operators, W11 .text estimate."""
    problems = []
    code = "\n".join(ln.split("//")[0] for ln in txt.split("\n"))        # comments excluded
    if re.search(r"[-+]%=?", code): problems.append(f"{name}: L12 Zig wraparound operator (-% / +%)")
    declared = set(re.findall(r"(?:var|const|param) (\w+)\s*[:=]", code))
    for arr in sorted(set(re.findall(r"->\s*(\w+)\[", code)) - declared):
        problems.append(f"{name}: L13 tensor_access reads undeclared array '{arr}'")
    # L14 (2026-12-03): halo views declared as mem4d DSDs.  The SDK 2.10 compiler rejected every Gray-Scott / SWE package
    # with two or three of them ("exceeded register limit for file 'SS' with limit 16", batch10/11 report) while the
    # packages with none passed; WL_BUNDLE_FIELDS=0 keeps every halo view mem1d
    v4 = re.findall(r"var (view_\w+) = @get_dsd\(mem4d_dsd", code)
    if len(v4) >= 2: problems.append(f"{name}: L14 {len(v4)} mem4d halo views ({', '.join(v4[:3])}) -- SS<=16 on the 2.10 compiler; generate with WL_BUNDLE_FIELDS=0")
    DSD = r"@(?:get_dsd|increment_dsd_offset|set_dsd_length|set_dsd_base_addr)\(|\bmem\(|\bview_dsd\("
    # names of file-level mem4d DSDs (view_RxC_sS rectangles, dsd2_* tile bases, hand-written ones)
    m4names = set(re.findall(r"(?:var|const) (\w+) = @get_dsd\(mem4d_dsd", code))
    is4 = lambda s: any(re.search(r"\b" + re.escape(nm) + r"\b", s) for nm in m4names) or "dsd2_" in s or "mem4d_dsd" in s
    text_lines = 0
    segs = {}
    for fname, body in _functions(txt):
        text_lines += sum(1 for ln in body[1:-1] if ln.strip() and not ln.strip().startswith("//"))
        b = "\n".join(ln.split("//")[0] for ln in body)
        m = re.match(r"seg_(\d+)", fname)
        if m: segs[int(m.group(1))] = b; continue
        # tile kernels and other functions: DSD variables of the function (any level) + the file-level bases they derive from
        decl = re.findall(r"(?:var|const) (\w+) = (@(?:get_dsd|increment_dsd_offset|set_dsd_length)\([^;]*)", b)
        if not decl: continue
        four = {nm for nm, ex in decl if is4(ex)} | {nm for nm in m4names if re.search(r"\b" + re.escape(nm) + r"\b", b)} | set(re.findall(r"\bdsd2_\w+", b))
        # a loop-level copy of a family (d3_i = @increment_dsd_offset(d3, ...)) advances the family's register and is not
        # counted twice (role_chol_8x8_256 on CS-3: tile_chol with 3 mem4d + 6 mem1d names including 4 such copies linked)
        one = {nm for nm, ex in decl if nm not in four and not re.match(r"d\d+_[A-Za-z]", nm)}
        # a mem1d DSD used only in straight-line code dies at its last use (stencil5: 17 straight-line mem1d DSDs in one
        # function linked on CS-3); the ones read inside a loop stay live for the loop.  Straight-line ones count 3 at most
        loop_text = "\n".join(ln for ln in body if ln.startswith("        "))
        one_loop = {nm for nm in one if re.search(r"\b" + re.escape(nm) + r"\b", loop_text)}
        n1 = len(one_loop) + min(3, len(one) - len(one_loop))
        est = DSR_MEM4D * len(four) + DSR_MEM1D * n1
        detail = f"{len(four)} mem4d ({', '.join(sorted(four))}) + {len(one_loop)} loop-live mem1d + {len(one) - len(one_loop)} straight-line mem1d DSDs"
        # calibration (CS-3): tile_chol with 3 mem4d + 4 mem1d (estimate 16) linked (role_chol_8x8_256, batch2);
        # tile_add with 4 mem4d (estimate 16) failed (role_chol25d, batch5).  So the count of mem4d objects is a hard
        # limit of MAX_MEM4D and the weighted estimate a second one
        if len(four) > MAX_MEM4D or est > DSR_BUDGET: problems.append(f"{name}: L9 fn {fname} needs about {est} DSRs with {len(four)} mem4d objects (limits {DSR_BUDGET}, {MAX_MEM4D}): {detail}")
        elif est > DSR_WARN: problems.append(f"{name}: W9 fn {fname} needs about {est} DSRs (> {DSR_WARN}): {detail}")
    # transfers in flight across the unrolled carrier's segments: posted bits accumulate until a wait mask covers them
    inflight = {}; peak = (0, 0, None)
    for k in sorted(segs):
        b = segs[k]
        for m in re.finditer(r"posted \|= (\d+); (@(?:fmovs|mov16|fadds|faddh)\([^;]*async[^;]*);", b):
            inflight[int(m.group(1))] = (DSR_MEM4D if is4(m.group(2)) else DSR_MEM1D) + 1
        tot = sum(inflight.values()); n4 = sum(1 for v in inflight.values() if v > DSR_MEM1D + 1)
        if (tot, n4) > peak[:2]: peak = (tot, n4, k)
        wm = re.search(r"wait_mask = (\d+)", b)
        if wm:
            for bit in list(inflight):
                if int(wm.group(1)) & bit: inflight.pop(bit)
    if peak[0] > DSR_BUDGET or peak[1] > MAX_MEM4D: problems.append(f"{name}: L9 seg_{peak[2]} has about {peak[0]} DSRs of transfers in flight, {peak[1]} on mem4d views (limits {DSR_BUDGET}, {MAX_MEM4D})")
    elif peak[0] > DSR_WARN: problems.append(f"{name}: W9 seg_{peak[2]} has about {peak[0]} DSRs of transfers in flight (> {DSR_WARN})")
    # memory: store_words from layout.csl (per PE, max), arrays and param arrays in this file
    bytes_ = 0
    size_of = {"f32": 4, "u32": 4, "i32": 4, "f16": 2, "i16": 2, "u16": 2, "u8": 1, "i8": 1, "bool": 1}
    for m in re.finditer(r"@zeros\(\[(\w+)\](\w+)\)", txt):
        n_, ty = m.group(1), m.group(2)
        if n_.isdigit(): bytes_ += int(n_) * size_of.get(ty, 4)
    for m in re.finditer(r"param \w+: \[(\d+)\](\w+)", txt): bytes_ += int(m.group(1)) * size_of.get(m.group(2), 2)
    # role programs (emit_role): the store and the descriptor are sized by two file-level constants
    for m in re.finditer(r"const (STORE_WORDS|DESC_WORDS): i16 = (\d+)", txt): bytes_ += int(m.group(2)) * (4 if m.group(1) == "STORE_WORDS" else 2)
    lay = os.path.join(d, "layout.csl")
    if os.path.exists(lay) and name.startswith("pe") and "store_words" in txt:
        ws = [int(x) for x in re.findall(r"\.store_words = (\d+)", open(lay).read())]
        if ws: bytes_ += max(ws) * (2 if "[store_words]f16" in txt else 4)
    if not name.startswith("pe"): return problems
    total = bytes_ + text_lines * TEXT_BYTES_PER_LINE
    detail = f"data {bytes_ // 1024} KB + code {text_lines * TEXT_BYTES_PER_LINE // 1024} KB ({text_lines} statement lines)"
    if total > MEM_BUDGET: problems.append(f"{name}: L10 per-PE memory estimate {total // 1024} KB > {MEM_BUDGET // 1024} KB, {detail}")
    elif total > MEM_WARN: problems.append(f"{name}: W10 per-PE memory estimate {total // 1024} KB (> {MEM_WARN // 1024} KB), {detail}")
    return problems

if __name__ == "__main__":
    dirs = sys.argv[1:] or sorted(glob.glob(_HERE + "/out_*"))
    bad = 0
    for d in dirs:
        p = lint_dir(d)
        w = WARNINGS.get(d, [])
        print(f"{os.path.basename(d):28s} {str(len(p)) + ' problems' if p else ('OK' if not w else 'OK-W' + str(len(w)))}"); bad += len(p)
        for x in p[:4]: print("    ", x)
        for x in w[:2]: print("     warning:", x)
    sys.exit(1 if bad else 0)
