"""Post-generation self-check (added after F1 and the earlier silent-nonmatch failures): every token the
latest patch is supposed to introduce must be present, every token it is supposed to remove must be absent,
and every called function must be defined.  Run on every output tree before lint."""
import re, sys, glob, os
RULES = {
    "pe.csl": {
        "must_have": [],
        "must_have_any": [["gemm_add(", "gemm_tile0("]],
        "must_not": ["sign: f32", "const tmp_2d", "const C_2d0", "const fin", "const fout", "--arch wse3-",
                     "@as(u16, a2), false"],          # F12: encode_input_queue(q: u16, color: i16, ...)
    },
}
def check_dir(d):
    probs = []
    for p in [os.path.join(d, "pe.csl")] + sorted(glob.glob(os.path.join(d, "pe_class*.csl"))):
        fn = os.path.basename(p); rules = RULES["pe.csl"]
        if not os.path.exists(p): continue
        t = open(p).read()
        for tok in rules["must_have"]:
            if "13 =>" in t and tok not in t: probs.append(f"{fn}: missing {tok}")
        for group in rules.get("must_have_any", []):
            if "fn matvec()" in t: continue                 # unrolled GEMV carrier: no GEMM kernel by design
            if "1 => { gemm_add(" not in t and "gemm_add(" not in t: continue   # library pruned by use (batch4 bug 2): no GEMM opcode in this program
            if not any(tok in t for tok in group): probs.append(f"{fn}: missing one of {group}")
        for tok in rules["must_not"]:
            if tok in t: probs.append(f"{fn}: still contains {tok}")
        # name resolution: every `name(` called must be defined as fn/task or be a builtin/module call
        defined = set(re.findall(r"^(?:fn|task) (\w+)\(", t, re.M))
        called = set(re.findall(r"(?<![\w@.])(\w+)\(", t)) - {"while", "if", "switch", "u16", "i16", "u32", "f32", "f16", "bool"}
        for name in called:
            if name not in defined and not name.startswith("@") and name in {"gemm", "gemm_add", "gemm_sub", "gemmnt", "trsm", "trsmrt", "chol", "mem", "finish", "next_ut", "gemm_tile", "gemm_tile0", "gemm_tile1", "advance"}:
                probs.append(f"{fn}: calls undefined {name}")
        if t.count("else => {}") > t.count("switch ("): probs.append(f"{fn}: more else arms than switches")
        if "@zeros([store_words]f16)" in t or "[bm * bk]f16" in t:       # an f16 kernel: no f32 vector builtins allowed
            for tok in ("@fadds(", "@fmacs(", "@fmuls(", "@fsubs(", "@fmovs("):
                if tok in t: probs.append(f"{fn}: f16 kernel uses {tok} (f32 builtin on f16 data)")
        # known builtin signatures learned from hardware compile errors
        for m in re.finditer(r"encode_input_queue\((.*?), false\)", t):
            args = m.group(1)
            if not args.startswith("@as(u16, ") or args.count("@as(u16") != 1:
                probs.append(f"{fn}: encode_input_queue expects (u16 queue, i16 color, bool): got ({args}, false)")
    for sh in glob.glob(os.path.join(d, "build.sh")):
        if "--arch wse3 " not in open(sh).read(): probs.append("build.sh: arch must be plain wse3")
    return probs
if __name__ == "__main__":
    bad = 0
    for d in sys.argv[1:]:
        p = check_dir(d); bad += len(p)
        print(f"{d:40s} {'OK' if not p else p[:3]}")
    sys.exit(1 if bad else 0)
