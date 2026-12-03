import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""Draw IR1 (block DAG, tile level) and IR2 (mapped DAG) with graphviz."""
import subprocess, numpy as np
from trsm_egraph import inst_2x2
from dag import from_egglog_expr, lower, TILE_OPS
from mapped import Mesh, map_dag, layout_2d_cyclic, layout_1d_row, simulate

# ---- numeric 2x2 example ----
vals = {"L11": np.array([[1,0],[2,1.]]), "L21": np.array([[1,1],[0,2.]]), "L22": np.array([[1,0],[1,1.]]),
        "B1": np.array([[1.],[4.]]), "B2": np.array([[6.],[9.]])}
shapes = {k: v.shape for k, v in vals.items()}
coords = {"L11": (0,0), "L21": (1,0), "L22": (1,1), "B1": (0,0), "B2": (1,0)}
root_e, targets = inst_2x2()

def fmt(v):
    v = np.asarray(v)
    if v.shape[1] == 1: return "[" + ", ".join(f"{x:g}" for x in v[:,0]) + "]ᵀ"
    return "[" + "; ".join(" ".join(f"{x:g}" for x in r) for r in v) + "]"

def values_of(d):
    val = {}
    for i in d.topo():
        n = d.nodes[i]; a = [val[j] for j in n.inputs]
        if n.op == "LEAF": val[i] = vals[n.name]
        elif n.op == "TRSM": val[i] = np.linalg.solve(a[0], a[1])
        elif n.op == "INV": val[i] = np.linalg.inv(a[0])
        elif n.op == "GEMM": val[i] = a[0] @ a[1]
        elif n.op == "ADD": val[i] = a[0] + a[1]
        elif n.op == "SUB": val[i] = a[0] - a[1]
        elif n.op == "NEG": val[i] = -a[0]
        elif n.op == "VSTACK": val[i] = np.vstack(a)
        elif n.op == "LBLOCK":
            A,C,D = a; val[i] = np.block([[A, np.zeros((A.shape[0], D.shape[1]))],[C, D]])
        else:
            A,B,C,D = a; val[i] = np.block([[A,B],[C,D]])
    return val

# ---------- IR1: two tile-level DAGs side by side ----------
def dag_dot(d, prefix, title):
    val = values_of(d)
    lines = [f'  subgraph "cluster_{prefix}" {{ label="{title}"; style="rounded"; color="#8899bb"; fontname="Helvetica-Bold";']
    for i in d.topo():
        n = d.nodes[i]
        if n.op == "LEAF":
            lines.append(f'    "{prefix}{i}" [label="{n.name}", fillcolor="#fff4d6"];')
        elif n.op in TILE_OPS:
            lines.append(f'    "{prefix}{i}" [label="{n.op}\\n{fmt(val[i])}\\n{d.flops(i):.0f} flop"];')
        else:
            lines.append(f'    "{prefix}{i}" [label="{n.op}\\n(view)", shape=plaintext, fillcolor="white", style="dashed,rounded"];')
    for i in d.topo():
        for k, j in enumerate(d.nodes[i].inputs):
            lines.append(f'    "{prefix}{j}" -> "{prefix}{i}" [label="{k+1}", fontsize=8];')
    lines.append("  }")
    return lines

d_sub = lower(from_egglog_expr(targets["substitution"], shapes, coords))
d_inv = lower(from_egglog_expr(targets["explicit inverse (distributed to leaves)"], shapes, coords))
lines = ["digraph G {", 'graph [rankdir=BT, fontname="Helvetica", nodesep=0.3, ranksep=0.5];',
         'node [shape=box, style="rounded,filled", fillcolor="#eef3ff", fontname="Helvetica", fontsize=10];',
         'edge [arrowsize=0.7, color="#555555"];']
lines += dag_dot(d_sub, "s", f"IR1 tile-level: substitution  ({d_sub.metrics()['flops']:.0f} flop, critical path {d_sub.metrics()['critical_path_flops']:.0f})")
lines += dag_dot(d_inv, "v", f"IR1 tile-level: explicit inverse  ({d_inv.metrics()['flops']:.0f} flop, critical path {d_inv.metrics()['critical_path_flops']:.0f})")
lines.append("}")
open("ir1_2x2.dot","w").write("\n".join(lines))
subprocess.run(["dot","-Tpng","-Gdpi=110","ir1_2x2.dot","-o","ir1_2x2.png"], check=True)

# ---------- IR2: mapped DAG on a 2x2 mesh (1d-row layout) for the substitution variant ----------
def mapped_dot(md, title, fname):
    d = md.dag; mesh = md.mesh
    lines = ["digraph G {", f'graph [rankdir=LR, compound=true, fontname="Helvetica", label="{title}", labelloc=t, fontsize=13, nodesep=0.25, ranksep=0.45];',
             'node [shape=box, style="rounded,filled", fillcolor="#eef3ff", fontname="Helvetica", fontsize=9];',
             'edge [arrowsize=0.6, color="#555555", fontsize=8];']
    pes = sorted({md.place[i] for i in d.topo()})
    for pe in pes:
        lines.append(f'  subgraph "cluster_{pe[0]}_{pe[1]}" {{ label="PE {pe}"; style="filled,rounded"; fillcolor="#f7f7f7"; color="#aaaaaa"; fontname="Helvetica-Bold";')
        items = [i for i in d.topo() if md.place[i] == pe and d.nodes[i].op != "VSTACK"]
        items.sort(key=lambda i: md.t_start[i])
        for i in items:
            n = d.nodes[i]
            if n.op == "LEAF":
                lines.append(f'    "n{i}" [label="{n.name}", fillcolor="#fff4d6"];')
            else:
                lines.append(f'    "n{i}" [label="{n.op} #{i}\\nt={md.t_start[i]:.2f}→{md.t_end[i]:.2f}"];')
        # serial order on the PE
        comp = [i for i in items if d.nodes[i].op in TILE_OPS]
        for a, b in zip(comp, comp[1:]):
            lines.append(f'    "n{a}" -> "n{b}" [style=invis];')
        lines.append("  }")
    # local data edges (solid) and comm edges (dashed, red)
    comm = {(e.tile, e.dst): e for e in md.edges}
    for i in d.topo():
        n = d.nodes[i]
        if n.op not in TILE_OPS: continue
        for j in n.inputs:
            if (j, md.place[i]) in comm:
                e = comm[(j, md.place[i])]
                lines.append(f'  "n{j}" -> "n{i}" [style=dashed, color="#c0392b", label="{e.hops} hop, {e.words} w\\n→{e.t_arrive:.2f}"];')
            else:
                lines.append(f'  "n{j}" -> "n{i}";')
    lines.append("}")
    open(fname + ".dot","w").write("\n".join(lines))
    subprocess.run(["dot","-Tpng","-Gdpi=110",fname+".dot","-o",fname+".png"], check=True)

mesh = Mesh(2, 2)
md = map_dag(d_sub, mesh, layout_1d_row(mesh)); simulate(md, vals)
m = md.metrics()
mapped_dot(md, f"IR2 mapped: substitution, 2x2 mesh, 1d-row layout — msgs={m['messages']} words={m['words']} makespan={m['makespan']:.2f}", "ir2_sub_1drow")
md = map_dag(d_inv, mesh, layout_2d_cyclic(mesh)); simulate(md, vals)
m = md.metrics()
mapped_dot(md, f"IR2 mapped: explicit inverse, 2x2 mesh, 2d-cyclic layout — msgs={m['messages']} words={m['words']} makespan={m['makespan']:.2f}", "ir2_inv_2dcyc")
print("done")
