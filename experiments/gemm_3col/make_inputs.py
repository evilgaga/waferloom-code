"""Regenerate the seeded inputs (A.npy, B.npy) in every column-2 directory; they are left out of the zip (512 MB)."""
import numpy as np, glob, os, re
for d in glob.glob("*/col2_meshgemm_*"):
    n = int(re.search(r"_(\d+)_f(16|32)$", d).group(1))
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n)).astype(np.float32); B = rng.standard_normal((n, n)).astype(np.float32)
    np.save(f"{d}/A.npy", A); np.save(f"{d}/B.npy", B); print("wrote", d)
