"""paper/make_fig2.py -- draws paper/fig/fig2_example.svg: the running example (C += A B, A 32x32 plaw:4 133 nnz,
B 32x4, 2x2 PEs) drawn CONCRETELY stage by stage, numbered 1-7 exactly as Figure 1.  Points at print size
(504 pt = \\textwidth), all text 9 pt.  Every number comes from paper/example_numbers.py (tile cycles 10 per
nonzero, words, the 2,259-cycle critical path) and from experiments/paper_example/spmm_2x2_32_N4_nnz (prog.json:
the per-PE instruction lists; classes=4 colors=2 prog=6; executor err 4.77e-07; csl_lint OK)."""
import os
out=[]; W,H=504,336
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="9">')
out.append('''<defs>
 <marker id="ak" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L6,3 L0,6 z" fill="#2b2b2b"/></marker>
 <marker id="ab" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#1f4e9c"/></marker>
 <marker id="ar" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#b23b3b"/></marker>
 <filter id="sh" x="-5%" y="-5%" width="115%" height="125%"><feDropShadow dx="0.8" dy="1" stdDeviation="0.8" flood-color="#000" flood-opacity="0.22"/></filter>
</defs>
<style>
 .box{stroke:#2b2b2b;stroke-width:0.5;fill:#fff}
 .dec{fill:#fdf0d5} .ver{fill:#eaf3ea}
 .lab{font-size:9px;font-weight:bold;fill:#111}
 .txt{font-size:9px;fill:#222}
 .mono{font-family:Courier,monospace;font-size:9px;fill:#222}
 .monob{font-family:Courier,monospace;font-size:9px;font-weight:bold;fill:#222}
 .best{font-size:9px;font-weight:bold;fill:#2a7f3f}
 .num{font-size:7.5px;font-weight:bold;fill:#fff}
 .node{fill:#f3f3f3;stroke:#2a7f3f;stroke-width:0.8}
</style>''')
def T(x,y,s,cls="txt",extra=""): out.append(f'<text x="{x}" y="{y}" class="{cls}" {extra}>{s}</text>')
def box(x,y,w,h,kind=""): out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" class="box {kind}" filter="url(#sh)"/>')
def line(x1,y1,x2,y2,c="#2b2b2b",w=0.7,m=None,dash=None):
    out.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{c}" stroke-width="{w}" fill="none"'+(f' marker-end="url(#{m})"' if m else '')+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
def rect(x,y,w,h,fill,stroke="#666",sw=0.35,rx=0): out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def circ(x,y,r,fill,stroke="#2b2b2b",sw=0.5): out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def numtitle(x,y,n,title):
    circ(x+5,y-3.2,4.6,"#2b2b2b","#2b2b2b"); T(x+5,y,str(n),"num",'text-anchor="middle"'); T(x+12,y,title,"lab")

# ---------------- 1  block DAG (reference style: inputs at the bottom, ops as circles, edges labelled by blocks)
box(4,4,200,146); numtitle(8,15,1,"Block DAG: 6 ops, 2 levels")
def node(x,y,lab,r=8):
    circ(x,y,r,"#f3f3f3","#2a7f3f",0.8); T(x,y+3,lab,"txt",'text-anchor="middle"')
IN=[("A00",22,"38"),("A10",52,"30"),("B0",82,""),("A01",112,"32"),("A11",142,"33"),("B1",172,"")]
for nm,x,nz in IN:
    T(x,133,nm,"monob",'text-anchor="middle"')
    if nz: T(x,143,f"{nz} nnz","txt",'text-anchor="middle" font-size="8"')
P=[("×",37,100,"P00"),("×",67,100,"P10"),("×",127,100,"P01"),("×",157,100,"P11")]
# A -> product edges, B -> both products of its column
for (nm,x,_),(op,px,py,pn) in zip([IN[0],IN[1],IN[3],IN[4]],P): line(x,125,px,py+9,"#2b2b2b",0.7,"ak")
for bx,(p1,p2) in ((82,(37,67)),(172,(127,157))):
    for px in (p1,p2): line(bx,125,px+ (3 if px<bx else -3),109,"#1f4e9c",0.7,"ab")
for op,px,py,pn in P: node(px,py,op)
AD=[("+",82,58,"C0"),("+",112,58,"C1")]
# chain: P00 + P01 -> C0 at PE(0,0); P10 + P11 -> C1 at PE(1,0)
for (src,dst,lab,dx) in ((37,82,"P00",-4),(127,82,"P01",4),(67,112,"P10",-4),(157,112,"P11",4)):
    line(src,91,dst+ (-3 if src<dst else 3),66,"#b23b3b" if abs(src-dst)>30 else "#2b2b2b",0.7,"ar" if abs(src-dst)>30 else "ak")
    mx,my=src+(dst-src)*0.3,88-(66-91)*0.3*0+0; T(mx+dx,86,lab,"txt",'text-anchor="middle" font-size="8"')
for op,px,py,pn in AD: node(px,py,op); line(px,py-9,px,32,"#2b2b2b",0.7,"ak"); T(px,29,pn,"monob",'text-anchor="middle"')
T(198,40,"× at the owner","txt",'text-anchor="end"'); T(198,50,"of its A block;","txt",'text-anchor="end"'); T(198,60,"red: sent to","txt",'text-anchor="end" fill="#b23b3b"'); T(198,70,"PE(i,0), chain","txt",'text-anchor="end" fill="#b23b3b"')

# ---------------- 2  closure search: three members of one e-class
box(210,4,160,146,"dec"); numtitle(214,15,2,"Closure search: one e-class")
out.append('<rect x="216" y="20" width="148" height="78" rx="4" fill="none" stroke="#b5651d" stroke-width="0.6" stroke-dasharray="1.8 1.2"/>')
def tree(x,y,shape):
    if shape=="chain":
        circ(x,y,3.4,"#f9dcc4"); T(x,y+2.6,"+","txt",'text-anchor="middle" font-size="7"')
        for dx in (-8,8): line(x,y+3.4,x+dx,y+12,"#555",0.5); rect(x+dx-3,y+12,6,4.5,"#1f4e9c","#1f4e9c")
    elif shape=="xp":
        circ(x,y,3.4,"#f9dcc4"); T(x,y+2.6,"+","txt",'text-anchor="middle" font-size="7"')
        line(x,y+3.4,x-9,y+9,"#555",0.5); circ(x-9,y+10,2.6,"#f9dcc4")
        for d2 in (-4,4): line(x-9,y+12.6,x-9+d2,y+17,"#555",0.5); rect(x-9+d2-1.8,y+17,3.6,3.5,"#1f4e9c","#1f4e9c")
        line(x,y+3.4,x+9,y+12,"#555",0.5); rect(x+9-3,y+12,6,4.5,"#1f4e9c","#1f4e9c")
    else:
        circ(x,y,3.4,"#d6e4f5"); T(x,y+2.6,"T","txt",'text-anchor="middle" font-size="7"')
        line(x,y+3.4,x,y+10,"#555",0.5); rect(x-8,y+11,7,4.5,"#1f4e9c","#1f4e9c"); rect(x+1,y+11,7,4.5,"#1f4e9c","#1f4e9c")
for k,(sh,nm,c1,c2,cls) in enumerate((("chain","chain","SpMM 2,259","SpMV 1,669","best"),("xp","xp=2 (I1²)","2,269","4 steps","txt"),("T","SUMMA (I5)","4,934","N=64: 7,484","txt"))):
    x=242+k*49; tree(x,32,sh); T(x,60,nm,"txt",'text-anchor="middle"'); T(x,71,c1,cls,'text-anchor="middle"'); T(x,81,c2,"txt",'text-anchor="middle"')
T(216,93,"24 enumerated + 10 extracted","txt",'font-size="8"')
T(216,108,"uniform 42|43|17|31: 1,459 / 2,591","txt")
T(216,119,"nnz cut 38|32|30|33: 1,669 / 2,259 ✓","best")
T(216,130,"I4 snake: 1,309 / 2,317  (SpMV / SpMM)","txt")
T(216,141,"egglog, 7 iterations; drop A01: outside","txt")

# ---------------- 3  cost of the kept schedule
box(376,4,124,146,"dec"); numtitle(380,15,3,"Cost: 2,259 cycles")
for k,s in enumerate(["tile: 58 / nonzero (CS-3 fit)","link 0.5 / word","HOP 5, TASK 5, SEG 40","","critical path, PE(0,0):","send post 5, × 2204+5","= 2214; wait 40 → 2254","P01 in: 1866+32 = 1898","fused add post 5 → 2259","PE(1,0): B0 46, × 1791,"]):
    T(382,30+k*11,s,"lab" if s.startswith("critical") else "txt")
T(382,146,"P11 in 2011, add → 2016","txt",'font-size="8"')

# ---------------- 4  mapping, lowering: grid + derived communication + timeline
box(4,156,200,144); numtitle(8,167,4,"Mapping, lowering: 2 colours, 3 steps")
gx,gy,cw,ch=12,176,32,24
for i in range(2):
    for j in range(2):
        rect(gx+j*cw,gy+i*ch,cw,ch,"#fff","#555",0.5); T(gx+j*cw+2,gy+i*ch+8,f"A{i}{j}","txt",'font-size="8"')
T(gx+2,gy+22,"P00,C0","txt",'font-size="7"'); T(gx+cw+2,gy+22,"P01","txt",'font-size="7"'); T(gx+2,gy+ch+22,"P10,C1","txt",'font-size="7"'); T(gx+cw+2,gy+ch+22,"P11","txt",'font-size="7"')
for j in range(2): line(gx+j*cw+cw-5,gy+3,gx+j*cw+cw-5,gy+ch+5,"#1f4e9c",0.9,"ab")
line(gx+cw+16,gy+13,gx+cw-3,gy+13,"#b23b3b",0.9,"ar",dash="2 1"); line(gx+cw+16,gy+ch+13,gx+cw-3,gy+ch+13,"#b23b3b",0.9,"ar")
T(84,184,"B_j ↓ col j: colour 2","txt",'fill="#1f4e9c"'); T(84,195,"P01 →: colour 3 (dashed)","txt",'fill="#b23b3b"'); T(84,206,"P11 →: colour 2","txt",'fill="#b23b3b"')
T(84,217,"queues 2–3; segments","txt"); T(84,228,"steps 0 cast+×, 1 send, 2 add","txt",'font-size="8"')
# timeline (model cycles, full width)
tx0,tx1=46,196; sc=(tx1-tx0)/2259
def bar(row,a,b,col,lab=""):
    y=236+row*11; rect(tx0+a*sc,y,(b-a)*sc,9,col,"#555",0.3)
    if lab: T(tx0+(a+b)/2*sc,y+7,lab,"txt",'text-anchor="middle" font-size="7"')
for r,nm in enumerate(("PE(0,0)","PE(0,1)","PE(1,0)","PE(1,1)")): T(tx0-2,236+r*11+7,nm,"txt",'text-anchor="end" font-size="7.5"')
bar(0,5,2214,"#dde8f7","× 2204"); bar(0,2214,2254,"#eee","40"); bar(0,2254,2259,"#f7dede","")
bar(1,5,1866,"#dde8f7","× 1856"); bar(1,1866,1898,"#f3d9a6","P01")
bar(2,0,46,"#c9d8ee",""); bar(2,46,1791,"#dde8f7","× 1740"); bar(2,1791,1831,"#eee","40"); bar(2,2011,2016,"#f7dede","")
bar(3,0,40,"#eee",""); bar(3,40,1959,"#dde8f7","× 1914"); bar(3,1959,2011,"#f3d9a6","P11")
line(tx0,281,tx1,281,"#555",0.5)
for t in (0,500,1000,1500,2259): T(tx0+t*sc,289,str(t),"txt",'text-anchor="middle" font-size="7"')
T(104,298,"cycles: blue ×, grey wait, tan send, red add post","txt",'text-anchor="middle" font-size="7"')

# ---------------- 5  carrier: per-PE instruction list
box(210,156,120,144); numtitle(214,167,5,"Carrier: unrolled")
T(216,181,"4 PE classes, 6 instr. max","txt")
T(216,194,"PE(1,0):","lab")
for k,s in enumerate(["RECV   B0  c2 72w","WAITM","STMT   k_coo_dense","RECVADD P11 c3 84w","WAIT","END"]): T(216,206+k*10,s,"mono",'font-size="8"')
T(216,272,"PE(0,0): SEND B0, STMT,","txt",'font-size="8"'); T(216,282,"RECVADD P01, WAIT, END","txt",'font-size="8"')
T(216,294,"size ∝ n² (2×2, n=32: fine)","txt",'font-size="8"')

# ---------------- 6  generated tile kernel
box(336,156,164,144); numtitle(340,167,6,"Tile kernel: 12 lines of CSL")
for k,s in enumerate(["Spec(\"C[i,k]+=A[i,j]*B[j,k]\",","  (coo, dense)) →","fn k_CAB_coo_dense(out, in0,","   in1, in2, N) {"," nnz=store[in0]; ri=in0+1;"," ci=ri+nnz; va=ci+nnz"," row = mem1d_dsd, length N"," while (k &lt; nnz) : (k += 1) {","  r=store[ri+k]; c=store[ci+k];","  v=store[va+k];","  @fmacs(O=row@out+r·N, O,","    X=row@in1+c·N, v) } }"]):
    T(342,181+k*9.3,s,"mono",'font-size="8"')
T(342,294,"+ numpy semantics + cost 58·nnz","txt",'font-size="8"')

# ---------------- 7  verification
box(4,306,496,24,"ver"); numtitle(8,317,7,"Verify + package:")
x=96
for s in ("numpy vs LAPACK 4.8e-7","ISA executor 4.8e-7","csl_lint OK","uniform pkg 7.2e-7"):
    circ(x,314,3.2,"#2a7f3f","#2a7f3f"); T(x+5,317,s,"txt"); x+=5+len(s)*4.6+9
T(8,328,"package experiments/paper_example/spmm_2x2_32_N4_nnz: layout.csl, pe_class0-3.csl, initial/expected stores, run.py","txt",'font-size="7.5" fill="#555"')
out.append('</svg>')
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fig','fig2_example.svg'),'w').write("\n".join(out))
