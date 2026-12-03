"""sim7: four more kernels with an outside baseline (2026-12-01), both dialects like sim6.
    python experiments/sim7/regen.py [--only pat]
  R  allreduce (gen_allreduce.py): 16x16 B=256 is CereBench's configuration (chain / xy two-phase, Tungsten .w) and
     8x8 B=256 the grid of everything else; chain = the CereBench chain shape on our carrier, searched = reduce_tree_search
  S  stencil_col T=1: one application of the 7-point column stencil, the window of the official 7pt-stencil-spmv (one spmv)
  M  SpMV on Matrix Market input: the two batch3 matrices as .mtx (the official spmv-hypersparse takes the same files)
     and an RMAT-512 matrix generated here (experiments/sim7/matrices/rmat_512.mtx)
  The 2D stencils (heat 9pt etc.) are the batch6 A packages (sim6 has them in both dialects); nothing to regenerate."""
import os, sys, subprocess, shutil, json
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable; ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
MTX = os.path.join(HERE, "matrices")


def rmat(n, nnz_target, seed=0, a=0.57, b=0.19, c=0.19):
    """R-MAT (Kronecker) pattern, the generator behind the official benchmark's rmat matrices; values uniform(0.5, 1.5)"""
    rng = np.random.default_rng(seed); k = int(np.log2(n)); rows, cols = [], []
    while len(set(zip(rows, cols))) < nnz_target:
        r = c_ = 0
        for _ in range(k):
            u = rng.random()
            q = 0 if u < a else 1 if u < a + b else 2 if u < a + b + c else 3
            r = 2 * r + (q >> 1); c_ = 2 * c_ + (q & 1)
        rows.append(r); cols.append(c_)
    pairs = sorted(set(zip(rows, cols)))
    return pairs


def write_mtx(path, n, pairs, rng):
    with open(path, "w") as f:
        f.write("%%MatrixMarket matrix coordinate real general\n%% R-MAT a=0.57 b=0.19 c=0.19, seed 0, values uniform(0.5,1.5)\n")
        f.write(f"{n} {n} {len(pairs)}\n")
        for i, j in pairs: f.write(f"{i + 1} {j + 1} {rng.uniform(0.5, 1.5):.6f}\n")


PKGS = [
    ("allreduce_chain_16x16_B256",    "ar", "--grid 16x16 --B 256 --tree chain"),
    ("allreduce_binary_16x16_B256",   "ar", "--grid 16x16 --B 256 --tree binary"),
    ("allreduce_bine_16x16_B256",     "ar", "--grid 16x16 --B 256 --tree bine"),
    ("allreduce_searched_16x16_B256", "ar", "--grid 16x16 --B 256 --tree searched"),
    ("allreduce_chain_8x8_B256",      "ar", "--grid 8x8 --B 256 --tree chain"),
    ("allreduce_searched_8x8_B256",   "ar", "--grid 8x8 --B 256 --tree searched"),
    ("stencil_col_8x8_Z64_T2",        "wc", "stencil --grid 8x8 --mapping column --Z 64 --T 2"),
    ("spmv_mtx_8x8_512_d05_searched",    "wc", f"spmv --grid 8x8 --n 512 --pattern mtx:{ROOT}/experiments/batch3/matrices/d05_512.mtx --N 1 --tree binary --format auto --reorder nnzsnake --split nnz"),
    ("spmv_mtx_8x8_512_plaw12_searched", "wc", f"spmv --grid 8x8 --n 512 --pattern mtx:{ROOT}/experiments/batch3/matrices/plaw12_512.mtx --N 1 --tree binary --format auto --reorder nnzsnake --split nnz"),
    ("spmv_mtx_8x8_512_rmat_uniform",    "wc", f"spmv --grid 8x8 --n 512 --pattern mtx:{MTX}/rmat_512.mtx --N 1 --tree binary --format csr"),
    ("spmv_mtx_8x8_512_rmat_searched",   "wc", f"spmv --grid 8x8 --n 512 --pattern mtx:{MTX}/rmat_512.mtx --N 1 --tree binary --format auto --reorder nnzsnake --split nnz"),
]


def run(cmd):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    last = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-1:]
    return r.returncode == 0, (last[0] if last else "")


if __name__ == "__main__":
    import numpy as np
    os.makedirs(MTX, exist_ok=True)
    if not os.path.exists(f"{MTX}/rmat_512.mtx"):
        pairs = rmat(512, 12 * 512); write_mtx(f"{MTX}/rmat_512.mtx", 512, pairs, np.random.default_rng(1)); print("wrote rmat_512.mtx", len(pairs), "nnz")
    lists = {"hw": [], "sim": []}; ok_all = True
    for arch in ("hw", "sim"):
        for name, kind, args in PKGS:
            if ONLY and ONLY not in name: continue
            out = os.path.join(HERE, arch, name); shutil.rmtree(out, ignore_errors=True)
            cmd = [PY, "compiler/gen_allreduce.py"] + args.split() + ["--arch", arch, "--out", out] if kind == "ar" else [PY, "wc.py", "gen"] + args.split() + ["--arch", arch, "--out", out]
            ok, last = run(cmd); ok_all &= ok
            print(("OK   " if ok else "FAIL ") + f"{arch}/{name}: {last[:150]}")
            if ok:
                lists[arch].append(name); open(os.path.join(out, "GEN_CMD"), "w").write(" ".join(cmd[1:]).replace(ROOT + "/", "") + "\n")
    for arch in ("hw", "sim"):          # the list follows PKGS order over the packages present (a --only run keeps the others)
        present = [n for n, _, _ in PKGS if os.path.isdir(os.path.join(HERE, arch, n))]
        open(os.path.join(HERE, f"packages_{arch}.txt"), "w").write("\n".join(present) + "\n")
    sys.exit(0 if ok_all else 1)
