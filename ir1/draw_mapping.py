import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""Draw the extracted mapping term on a 4x4 group as a dataflow graph with distributions."""
import subprocess
from dist_egraph import *

N, R = 16, 4096
shapes = {"L11": (N, N), "L21": (N, N), "L22": (N, N), "B1": (N, R), "B2": (N, R)}
X1 = dtrsm(D("L11"), D("B1"))
X2s = dtrsm(D("L22"), dsub(D("B2"), dgemm(D("L21"), X1)))
g = Group(4, 4)
E = EG(*saturate(X2s), shapes)
cost, term, _, _ = extract(E, g)

lines = ["digraph G {", 'graph [rankdir=BT, fontname="Helvetica", nodesep=0.35, ranksep=0.5, label="best mapping of the 2x2-block substitution step on a 4x4 PE group, N=16, R=4096, total cost 339,920", labelloc=t];',
         'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
         'edge [arrowsize=0.7, fontsize=9, fontname="Helvetica"];']
ids = {}
def nid(t):
    if id(t) not in ids: ids[id(t)] = f"n{len(ids)}"
    return ids[id(t)]
def emit(t):
    if id(t) in emitted: return
    emitted.add(id(t))
    op = t[0]
    if op == "D":
        m, n = shapes[t[1]]
        lines.append(f'  {nid(t)} [label="{t[1]}\\n{m}×{n}  [MC,MR]", fillcolor="#fff4d6"];'); return
    for c in t[1:]:
        if isinstance(c, tuple): emit(c)
    if op == "redist":
        src = typecheck(t[1]); m, n = shape_of(t[1], shapes)
        c = redist_cost(src, (t[2], t[3], ""), m, n, g)
        how = {("MC","MR","MC","STAR"): "allgather along PE rows", ("MC","MR","STAR","MR"): "allgather along PE cols",
               ("MC","STAR","MC","MR"): "local discard (free)", ("STAR","MR","MC","MR"): "local discard (free)"}.get((src[0],src[1],t[2],t[3]), "")
        lines.append(f'  {nid(t)} [label="redist → [{t[2]},{t[3]}]\\n{how}\\ncost {c:,.0f}", fillcolor="#fde2e2", style="rounded,filled,dashed"];')
        lines.append(f'  {nid(t[1])} -> {nid(t)} [label="[{src[0]},{src[1]}]"];')
    else:
        dims = [shape_of(c, shapes) for c in t[1:] if isinstance(c, tuple)]
        c = kernel_cost(op, dims, g); d = typecheck(t)
        desc = {"ltrsm_pipe": "4 row-stages down the group;\\neach PE: 4×4 tri-solve × 1024 cols",
                "lgemm_C": "each PE: (4×16)·(16×1024) local GEMM",
                "lsub": "local, aligned"}.get(op, "")
        lines.append(f'  {nid(t)} [label="{op}\\n{desc}\\ncost {c:,.0f}", fillcolor="#eef3ff"];')
        for k, ch in enumerate([c for c in t[1:] if isinstance(c, tuple)]):
            dd = typecheck(ch)
            lines.append(f'  {nid(ch)} -> {nid(t)} [label="[{dd[0]},{dd[1]}]"];')
emitted = set()
emit(term)
lines.append("}")
open("mapping_4x4.dot", "w").write("\n".join(lines))
subprocess.run(["dot", "-Tpng", "-Gdpi=110", "mapping_4x4.dot", "-o", "mapping_4x4.png"], check=True)
