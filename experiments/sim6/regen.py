"""sim6: every package still waiting for a CS-3 slot (batch5 C/D/E + batch6 P/A/B/M), regenerated for the SDK
simulator in BOTH dialects (2026-12-01).

    python experiments/sim6/regen.py                  -> sim6/hw/<pkg> (appliance dialect: the server's cslc + its simulator)
                                                        sim6/sim/<pkg> (SDK 1.4.0 dialect: .fabric_color on DSDs, simd_64)
    python experiments/sim6/regen.py --check          -> regenerate the hw dialect into a scratch dir and diff every .csl
                                                        against the batch5/batch6 package of the same name (the generation
                                                        commands below were reconstructed from the package names; --check
                                                        is the proof they are the same packages)
    python experiments/sim6/regen.py --only spmm      -> name filter

Every command is the one wc.py / stencil_eq.py usage documents; nothing here is a new design.  The two trees differ
only in the dialect switch (emit_interp / emit_role `arch`), so the sim package of a name is the hw package of that
name with .fabric_color on its DSDs.
"""
import os, sys, subprocess, shutil, json, filecmp, glob
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CHECK = "--check" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None

# (package name, kind, args)    kind: wc = wc.py gen ..., st = stencil_eq.py ..., gemvjson = gen_gemv_tree.build with a tree from hw/gemv_trees_batch5.json
PKGS = [
    # --- batch5 C: same precision as the strongest baseline (WaferLLM / CereSpMM are f16)
    ("gemm_generic_cyclic_8x8_64_tiles_f16",   "wc", "dag --alg gemm --grid 8x8 --n 64 --b 8 --place cyclic --tiles --dtype f16"),
    ("gemm_generic_cyclic_8x8_128_tiles_f16",  "wc", "dag --alg gemm --grid 8x8 --n 128 --b 8 --place cyclic --tiles --dtype f16"),
    ("spmm_csr_8x8_512_d05_N8_binary_f16",     "wc", "spmv --grid 8x8 --n 512 --pattern elem:0.05 --N 8 --tree binary --format csr --dtype f16"),
    ("spmm_csr_8x8_512_plaw12_N8_binary_f16",  "wc", "spmv --grid 8x8 --n 512 --pattern plaw:12 --N 8 --tree binary --format csr --dtype f16"),
    ("spmm_csr_8x8_512_d05_N16_binary_f16",    "wc", "spmv --grid 8x8 --n 512 --pattern elem:0.05 --N 16 --tree binary --format csr --dtype f16"),
    ("spmm_csr_8x8_512_plaw12_N16_binary_f16", "wc", "spmv --grid 8x8 --n 512 --pattern plaw:12 --N 16 --tree binary --format csr --dtype f16"),
    ("spmm_csr_8x8_512_d05_N32_binary_f16",    "wc", "spmv --grid 8x8 --n 512 --pattern elem:0.05 --N 32 --tree binary --format csr --dtype f16"),
    ("spmm_csr_8x8_512_plaw12_N32_binary_f16", "wc", "spmv --grid 8x8 --n 512 --pattern plaw:12 --N 32 --tree binary --format csr --dtype f16"),
    ("gemv_twolevel2_8x8_64_f16_taskproto",    "wc", "gemv --grid 8x8 --n 64 --tree twolevel2 --dtype f16 --task-protocol"),
    ("gemv_kary3_8x8_64_f16_taskproto",        "wc", "gemv --grid 8x8 --n 64 --tree kary3 --dtype f16 --task-protocol"),
    # --- batch5 D: the size point
    ("role_lu_8x8_256",                        "wc", "role --alg lu --grid 8x8 --n 256 --b 8"),
    # --- batch5 E: GEMV trees after the R13 double trees entered the space (MeshGEMV's shape)
    ("gemv_double_bine_8x8_64_f16_taskproto",  "wc", "gemv --grid 8x8 --n 64 --tree double_bine --dtype f16 --task-protocol"),
    ("gemv_bine_8x8_512_f16_taskproto",        "wc", "gemv --grid 8x8 --n 512 --tree bine --dtype f16 --task-protocol"),
    ("gemv_double_best_8x8_512_f16_taskproto", "gemvjson", "512"),
    # --- batch6 P: DSR calibration probes (2, 3, 4 mem4d objects in one @fmacs; probe_4 is expected to fail SS<=16)
    ("dsr_probe_2_mem4d",                      "st", "--app dsr2 --grid 2x2 --tile 8x8 --T 2 --dsr-budget 0 --no-split3 --no-flat2d"),
    ("dsr_probe_3_mem4d",                      "st", "--app dsr3 --grid 2x2 --tile 8x8 --T 2 --dsr-budget 0 --no-split3 --no-flat2d"),
    ("dsr_probe_4_mem4d",                      "st", "--app dsr4 --grid 2x2 --tile 8x8 --T 2 --dsr-budget 0 --no-split3 --no-flat2d"),
    # --- batch6 A: the three equation stencils (FLAT_2D: every tile statement one mem1d sweep, no mem4d)
    ("heateq9pt_4x6_t2_T30",                   "st", "--app heateq9pt --grid 4x6 --tile 2x2 --T 30"),
    ("heateq9pt_4x6_t2_T30_strips",            "st", "--app heateq9pt --grid 4x6 --tile 2x2 --T 30 --halo strips"),
    ("heateq9pt_8x8_t8_T10",                   "st", "--app heateq9pt --grid 8x8 --tile 8x8 --T 10"),
    ("heateq9pt_8x8_t8_T10_1d",                "st", "--app heateq9pt --grid 8x8 --tile 8x8 --T 10 --form 1d"),
    ("grayscott_2x2_t4_T10",                   "st", "--app grayscott --grid 2x2 --tile 4x4 --T 10"),
    ("grayscott_4x4_t2_T10",                   "st", "--app grayscott --grid 4x4 --tile 2x2 --T 10"),
    ("grayscott_8x8_t8_T10",                   "st", "--app grayscott --grid 8x8 --tile 8x8 --T 10"),
    ("grayscott_8x8_t8_T10_1d",                "st", "--app grayscott --grid 8x8 --tile 8x8 --T 10 --form 1d"),
    ("swe_2x2_t4_T50",                         "st", "--app swe --grid 2x2 --tile 4x4 --T 50"),
    ("swe_8x8_t1_T50",                         "st", "--app swe --grid 8x8 --tile 1x1 --T 50"),
    ("swe_8x8_t4_T10",                         "st", "--app swe --grid 8x8 --tile 4x4 --T 10"),
    ("swe_8x8_t4_T10_1d",                      "st", "--app swe --grid 8x8 --tile 4x4 --T 10 --form 1d"),
    # --- batch6 B: 2.5D Cholesky role programs
    ("role_chol25d_c4_s02_8x8_64",             "wc", "role --alg chol --grid 8x8 --n 64 --b 8 --layers 4 --layer-tree binary --layer-shift 0,2"),
    ("role_chol25d_c4_s02_8x8_128",            "wc", "role --alg chol --grid 8x8 --n 128 --b 8 --layers 4 --layer-tree binary --layer-shift 0,2"),
    # --- batch6 M: the memory decision's pick for GEMM n=128 (b=16 fits, b=8 does not)
    ("gemm_generic_cyclic_8x8_128_b16_tiles",     "wc", "dag --alg gemm --grid 8x8 --n 128 --b 16 --place cyclic --tiles"),
    ("gemm_generic_cyclic_8x8_128_b16_tiles_f16", "wc", "dag --alg gemm --grid 8x8 --n 128 --b 16 --place cyclic --tiles --dtype f16"),
]
ORIG = {}   # name -> the batch5/batch6 hw package (for --check)
for b in ("batch5", "batch6"):
    for d in glob.glob(f"{ROOT}/experiments/{b}/hw/*/"):
        ORIG.setdefault(os.path.basename(d.rstrip("/")), d.rstrip("/"))


def run(cmd, cwd=ROOT):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    last = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-1:] if r.stdout or r.stderr else []
    return r.returncode == 0, (last[0] if last else "")


def gen(name, kind, args, arch, out):
    shutil.rmtree(out, ignore_errors=True)
    if kind == "wc":
        return run([PY, "wc.py", "gen"] + args.split() + ["--arch", arch, "--out", out])
    if kind == "st":
        return run([PY, "stencil_eq.py"] + args.split() + ["--arch", arch, "--out", out])
    if kind == "gemvjson":
        code = (f"import sys, json; sys.path.insert(0, '{ROOT}'); sys.path.insert(0, '{ROOT}/compiler')\n"
                f"import emit_df_unrolled; emit_df_unrolled.PROTOCOL = 'task'\n"
                f"import gen_gemv_tree as G, reduce_tree_search as RS\n"
                f"t = RS.tree_from_json(json.load(open('{ROOT}/experiments/batch5/hw/gemv_trees_batch5.json'))['{name}'])\n"
                f"G.build(8, {args}, t, 'f16', '{'wse3-hw' if arch == 'hw' else 'wse3-sim-1.4'}', '{out}')\n")
        return run([PY, "-c", code])
    raise ValueError(kind)


def same_csl(a, b):
    """every .csl / .json of a vs b byte-identical (README/run.log excluded)"""
    bad = []
    for f in sorted(os.listdir(a)):
        if not (f.endswith(".csl") or f.endswith(".json")): continue
        if not os.path.exists(os.path.join(b, f)) or not filecmp.cmp(os.path.join(a, f), os.path.join(b, f), shallow=False): bad.append(f)
    return bad


if __name__ == "__main__":
    ok_all = True
    if CHECK:
        scratch = os.path.join(HERE, "_check"); os.makedirs(scratch, exist_ok=True)
        for name, kind, args in PKGS:
            if ONLY and ONLY not in name: continue
            if name not in ORIG: print(f"----  {name}: no batch5/batch6 original"); continue
            out = os.path.join(scratch, name); ok, last = gen(name, kind, args, "hw", out)
            if not ok: print(f"FAIL  {name}: {last}"); ok_all = False; continue
            bad = same_csl(ORIG[name], out)
            print(("SAME  " if not bad else "DIFF  ") + name + ("" if not bad else ": " + " ".join(bad[:6])))
            ok_all &= not bad
        sys.exit(0 if ok_all else 1)
    lists = {"hw": [], "sim": []}
    for arch in ("hw", "sim"):
        for name, kind, args in PKGS:
            if ONLY and ONLY not in name: continue
            out = os.path.join(HERE, arch, name); ok, last = gen(name, kind, args, arch, out)
            print(("OK   " if ok else "FAIL ") + f"{arch}/{name}" + ("" if ok else ": " + last)); ok_all &= ok
            if ok: lists[arch].append(name)
            if ok: open(os.path.join(out, "GEN_CMD"), "w").write({"wc": "python wc.py gen ", "st": "python stencil_eq.py ", "gemvjson": "gen_gemv_tree.build(tree from batch5/hw/gemv_trees_batch5.json, n="}[kind] + args + f" --arch {arch}\n")
    for arch in ("hw", "sim"):
        open(os.path.join(HERE, f"packages_{arch}.txt"), "w").write("\n".join(lists[arch]) + "\n")
    sys.exit(0 if ok_all else 1)
