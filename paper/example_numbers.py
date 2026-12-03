"""reproduces every number quoted in paper/sec3_overview.tex (run from the repo root)"""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, sparse as SP, tensor_stmt as TS, spmv_extract as SE, kernelgen as KG
h = w = 2; n = 32
A = SP.sparse_matrix(n, "plaw:4", seed=0); rng = np.random.default_rng(1)
print("A nnz", int((A != 0).sum()), "per block", [[int((A[i*16:(i+1)*16, j*16:(j+1)*16] != 0).sum()) for j in range(2)] for i in range(2)])
for N in (4, 64):
    B = rng.standard_normal((n, N)).astype(np.float32)
    g, S, m, info = TS.spmv_from_stmt(h, w, A, B, N, "chain", 1, SP.partition(A, h, w, "uniform"), generated=True)
    stmt = TS.Stmt("C[i,k] += A[i,j] * B[j,k]"); cuts = {"i": [0, 16, 32], "j": [0, 16, 32], "k": [0, N // 2, N]}
    g2, S2, m2, info2 = TS.build(stmt, cuts, {"A": ("i", "j"), "B": ("j", "k"), "C": ("i", "k")}, "cyclic", h, w, {"j": {"group": "all"}}, {"A": A, "B": B}, N_of=N // 2, formats={"A": "auto"}, generated=True, name="summa")
    print(f"N={N}: A-stationary chain: ops {len(g.ops)} steps {len(S.steps)} calib2 {TS._calib2(S)} | C-stationary (SUMMA): ops {len(g2.ops)} steps {len(S2.steps)} calib2 {TS._calib2(S2)}")
rb, cb = SP.partition(A, h, w, "nnz"); B4 = np.random.default_rng(1).standard_normal((n, 4)).astype(np.float32)
g3, S3, m3, info3 = TS.spmv_from_stmt(h, w, A, B4, 4, "chain", 1, (rb, cb), generated=True)
print("nnz cut", rb, cb, "blocks", [[int((A[rb[i]:rb[i+1], cb[j]:cb[j+1]] != 0).sum()) for j in range(2)] for i in range(2)],
      "SpMM N=4 chain calib2", TS._calib2(S3), "A words", [len(SP.pack_tile(A[rb[i]:rb[i+1], cb[j]:cb[j+1]], "coo")) for i in range(2) for j in range(2)])
for kind in ("nnzsnake", "rcm"):
    Ap = SP.reorder(A, kind, h, w)[0]; print(kind, "uniform blocks", [[int((Ap[i*16:(i+1)*16, j*16:(j+1)*16] != 0).sum()) for j in range(2)] for i in range(2)])
X = rng.standard_normal(n).astype(np.float32)
c = SE.candidates(A, h, w, 1); sc = sorted(((SE.calib2_of(A, X, h, w, 1, e)[0], i) for i, e in enumerate(c))); e = c[sc[0][1]]
print("extraction: candidates", len(c), "best calib2", sc[0][0], "rows", e["rbnd"], "cols", e["cbnd"], "tree", SE.tree_str(e["tree"]))
enum = SP.spmv_search(h, w, A, 1, ("chain", "binary"), ("auto",), (1, 2), ("none", "rcm", "nnzsnake"), ("uniform", "nnz")); eb = min(enum, key=lambda r: r["calib2"])
print("enumeration:", len(enum), "points, best", eb["calib2"], eb["split"], eb["tree"], "xp", eb["xp"], eb["reorder"])
for r in sorted(enum, key=lambda r: r["calib2"]): print("   ", r["tree"], "xp", r["xp"], r["split"], r["reorder"], "steps", r["steps"], "calib2", r["calib2"])
print("kernel lines:", len(KG.Spec("C[i,k] += A[i,j] * B[j,k]", ("coo", "dense")).csl().splitlines()))

# ---- Figure 2 panel 3: the cost terms of the kept schedule (A-stationary, nnz cut, chain, N=4), reproduced by hand
# with the calib2 constants used by tensor_stmt._calib2 (HOP=5, LINK_W=0.5, TASK=5, HOP_PT=1, SEG=40, cut-through, overlap)
HOP, LINK_W, TASK, SEG = 5, 0.5, 5, 40
oc = S3.op_cycles
tile = {pe: (oc(name, ins, outs, pe) if True else None) for st in S3.steps for pe, ops in st.ops.items() for name, _, ins, outs in ops if name != "add"}
wB = {j: S3.words_of(("B", 0, j)) for j in range(2)}; wP = {i: S3.words_of(("P", i, 1)) for i in range(2)}
print("tile cycles per product (SPMM_CYC_PER_NZ + N = 50 per stored nonzero, calibrated 2026-11-28):", tile, "| B_j words", wB, "| P_i1 words", wP)
# fused add (cost_dag keyed by the add's own step since 2026-11-28): the add rides on the receive and costs the PE one
# task post (TASK) once both partials are present.  SEG (40) is charged to a PE in every step in which it waits for a
# receive, before its ops of that step.
# PE(1,1): waits for B1 in step 0 (SEG 40; B1 itself arrives at 38) -> product 330 + TASK = 375 -> send P11: HOP + 84*LINK_W + TASK -> 427
arrB1 = HOP + wB[1] * LINK_W + TASK; t11 = max(arrB1, SEG) + tile[(1, 1)] + TASK; arr11 = t11 + HOP + wP[1] * LINK_W + TASK
# PE(1,0): B0 arrives 46 (after the SEG of step 0) -> product 300 + TASK = 351 -> SEG in step 1 (waits P11) -> fused add post
arrB0 = HOP + wB[0] * LINK_W + TASK; t10 = max(arrB0, SEG) + tile[(1, 0)] + TASK; end10 = max(t10 + SEG, arr11) + TASK
# PE(0,1): posts the B1 send (TASK) -> product 320 + TASK = 330 -> send P01: HOP + 44*LINK_W + TASK -> 362
arr01 = TASK + tile[(0, 1)] + TASK + HOP + wP[0] * LINK_W + TASK
# PE(0,0): posts the B0 send (TASK) -> product 380 + TASK = 390 -> SEG in step 1 (waits P01) -> fused add post -> 435: the critical path
t00 = TASK + tile[(0, 0)] + TASK; end00 = max(t00 + SEG, arr01) + TASK
print(f"critical path PE(0,0): send post {TASK}; product ends {t00}; SEG {SEG}; P01 arrives {arr01}; fused add post -> {end00}  | PE(1,0): B0 {arrB0}, product {t10}, P11 arrives {arr11} (PE(1,1) {t11} + send), ends {end10}  == calib2 {TS._calib2(S3)}")
assert end00 == TS._calib2(S3), (end00, end10, TS._calib2(S3))
