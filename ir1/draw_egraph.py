import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""Render the saturated 2x2 TRSM e-graph with graphviz.
E-classes are dashed boxes labelled with the VALUE they compute (using the
numeric example L=[[1,0,0,0],[2,1,0,0],[1,1,1,0],[0,2,1,1]], B=[1,4,6,9]);
e-nodes are solid boxes inside; an edge from an e-node to a box means
"this input is any member of that e-class"."""
from trsm_egraph import *
import json, numpy as np, subprocess, functools

root_e, _ = inst_2x2()
eg = EGraph()
for r in build_rules(): eg.register(r)
root = eg.let("root", root_e)
eg.run(40)
j = json.loads(eg._serialize().to_json())
nodes = j["nodes"]
cls_of = {nid: n["eclass"] for nid, n in nodes.items()}
by_cls = {}
for nid, n in nodes.items(): by_cls.setdefault(n["eclass"], []).append((nid, n))

# ---- numeric evaluation of each class (to label boxes with values) ----
L11 = np.array([[1,0],[2,1.]]); L21 = np.array([[1,1],[0,2.]]); L22 = np.array([[1,0],[1,1.]])
B1 = np.array([[1],[4.]]); B2 = np.array([[6],[9.]])
leaf = {"L11":L11,"L21":L21,"L22":L22,"B1":B1,"B2":B2}
@functools.lru_cache(None)
def val(c):
    for nid, n in by_cls[c]:
        op = n["op"].strip('"'); ch = [cls_of[x] for x in n["children"]]
        try:
            if op == "Mat":
                name = by_cls[ch[0]][0][1]["op"].strip('"'); return leaf[name]
            if op == "solve": return np.linalg.solve(val(ch[0]), val(ch[1]))
            if op == "inv": return np.linalg.inv(val(ch[0]))
            if op == "neg": return -val(ch[0])
            if op == "· * ·": return val(ch[0]) @ val(ch[1])
            if op == "· + ·": return val(ch[0]) + val(ch[1])
            if op == "· - ·": return val(ch[0]) - val(ch[1])
            if op == "vblock": return np.vstack([val(ch[0]), val(ch[1])])
            if op == "lblock":
                a, c_, d = val(ch[0]), val(ch[1]), val(ch[2])
                return np.block([[a, np.zeros((a.shape[0], d.shape[1]))],[c_, d]])
        except Exception: continue
    raise RuntimeError(c)

ops_seen = {n["op"] for n in nodes.values()}
# normalise op names
def opname(op):
    op = op.strip('"')
    return {"· * ·":"×", "· + ·":"+", "· - ·":"−"}.get(op, op)

# ---- class ordering / naming (BFS from root) ----
pointed = {cls_of[c] for n in nodes.values() for c in n["children"]}
rootc = [c for c in by_cls if c not in pointed][0]
order, seen, q = [], set(), [rootc]
while q:
    c = q.pop(0)
    if c in seen: continue
    seen.add(c); order.append(c)
    for nid, n in by_cls[c]:
        for ch in n["children"]: q.append(cls_of[ch])
cid = {c: f"C{i}" for i, c in enumerate(order)}

def fmt(v):
    v = np.asarray(v)
    if v.shape[1] == 1: return "[" + ", ".join(f"{x:g}" for x in v[:,0]) + "]ᵀ"
    return "[" + "; ".join(" ".join(f"{x:g}" for x in row) for row in v) + "]"

def is_leaf_cls(c):
    ns = by_cls[c]
    return len(ns) == 1 and (not ns[0][1]["children"] or ns[0][1]["op"].strip('"') == "Mat")

lines = ["digraph G {", 'graph [rankdir=TB, compound=true, fontname="Helvetica", nodesep=0.25, ranksep=0.6, splines=true];',
         'node [shape=box, style="rounded,filled", fillcolor="#eef3ff", fontname="Helvetica", fontsize=11];',
         'edge [arrowsize=0.7, color="#555555"];']
str_cls = set()
for c in order:
    ns = by_cls[c]
    if len(ns) == 1 and not ns[0][1]["children"]:
        str_cls.add(c); continue          # string literal, skip
    if is_leaf_cls(c):
        name = by_cls[cls_of[ns[0][1]["children"][0]]][0][1]["op"].strip('"')
        lines.append(f'  "{c}" [label="{name}", fillcolor="#fff4d6"];')
        continue
    v = fmt(val(c))
    lines.append(f'  subgraph "cluster_{c}" {{ style="dashed,rounded"; color="#8899bb"; fontsize=11; fontname="Helvetica-Bold";')
    lines.append(f'    label="{cid[c]}   value = {v}";')
    for nid, n in ns:
        op = opname(n["op"])
        # label with op and placeholder slots
        k = len(n["children"])
        slots = ", ".join("□" for _ in range(k))
        lines.append(f'    "{nid}" [label="{op}({slots})"];')
    lines.append("  }")
# edges
for c in order:
    if c in str_cls: continue
    for nid, n in by_cls[c]:
        if n["op"].strip('"') == "Mat": continue
        for i, ch in enumerate(n["children"]):
            cc = cls_of[ch]
            if cc in str_cls: continue
            if is_leaf_cls(cc):
                lines.append(f'  "{nid}" -> "{cc}" [label="{i+1}", fontsize=8];')
            else:
                tgt = by_cls[cc][0][0]
                lines.append(f'  "{nid}" -> "{tgt}" [lhead="cluster_{cc}", label="{i+1}", fontsize=8];')
lines.append("}")
open("egraph_2x2.dot","w").write("\n".join(lines))
subprocess.run(["dot","-Tpng","-Gdpi=110","egraph_2x2.dot","-o","egraph_2x2.png"], check=True)
subprocess.run(["dot","-Tsvg","egraph_2x2.dot","-o","egraph_2x2.svg"], check=True)
print("classes:", len(order), "nonleaf:", sum(1 for c in order if not is_leaf_cls(c) and c not in str_cls))
print("root value", fmt(val(rootc)))

# ---------- second picture: core subgraph only ----------
keep = {"C0","C1","C2","C3","C4","C5","C6","C12","C13","C14","C16","C23"}
inv_cid = {v:k for k,v in cid.items()}
lines = ["digraph G {", 'graph [rankdir=TB, compound=true, fontname="Helvetica", nodesep=0.3, ranksep=0.7];',
         'node [shape=box, style="rounded,filled", fillcolor="#eef3ff", fontname="Helvetica", fontsize=12];',
         'edge [arrowsize=0.7, color="#555555"];']
for c in order:
    if c in str_cls: continue
    if is_leaf_cls(c):
        name = by_cls[cls_of[by_cls[c][0][1]["children"][0]]][0][1]["op"].strip('"')
        lines.append(f'  "{c}" [label="{name}", fillcolor="#fff4d6"];'); continue
    if cid[c] not in keep: continue
    v = fmt(val(c))
    lines.append(f'  subgraph "cluster_{c}" {{ style="dashed,rounded"; color="#8899bb"; fontsize=12; fontname="Helvetica-Bold"; label="{cid[c]}   value = {v}";')
    for nid, n in by_cls[c]:
        k = len(n["children"]); slots = ", ".join("□" for _ in range(k))
        lines.append(f'    "{nid}" [label="{opname(n["op"])}({slots})"];')
    lines.append("  }")
elided = set()
for c in order:
    if c in str_cls or is_leaf_cls(c) or cid[c] not in keep: continue
    for nid, n in by_cls[c]:
        for i, ch in enumerate(n["children"]):
            cc = cls_of[ch]
            if cc in str_cls: continue
            if is_leaf_cls(cc):
                lines.append(f'  "{nid}" -> "{cc}" [label="{i+1}", fontsize=9];')
            elif cid[cc] in keep:
                lines.append(f'  "{nid}" -> "{by_cls[cc][0][0]}" [lhead="cluster_{cc}", label="{i+1}", fontsize=9];')
            else:
                e = f"el_{cc}"
                if e not in elided:
                    elided.add(e)
                    lines.append(f'  "{e}" [label="{cid[cc]}\\n{fmt(val(cc))}\\n(…)", shape=note, fillcolor="#f2f2f2", fontsize=10];')
                lines.append(f'  "{nid}" -> "{e}" [label="{i+1}", fontsize=9, style=dashed];')
lines.append("}")
open("egraph_2x2_core.dot","w").write("\n".join(lines))
subprocess.run(["dot","-Tpng","-Gdpi=120","egraph_2x2_core.dot","-o","egraph_2x2_core.png"], check=True)
