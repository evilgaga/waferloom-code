"""paper/make_fig1.py -- draws paper/fig/fig1_pipeline.svg (overview) in POINTS at print size:
the canvas is 504 pt wide (= \\textwidth), so every font size here is the printed size: body 9 pt (ACM sigconf
body), box titles 9 pt bold, panel titles 10 pt bold.  Sub-stages are numbered 1-7 in execution order and
joined by arrows; the three outer panels carry names only.  Numbers: batch-2 CS-3 measurements
(experiments/README_experiments.md §24)."""
import os, random, math
out=[]; W,H=504,318
F=9  # body font (pt)
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="{F}">')
out.append('''<defs>
 <marker id="ak" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L6,3 L0,6 z" fill="#2b2b2b"/></marker>
 <marker id="ab" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#1f4e9c"/></marker>
 <marker id="ag" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#2a7f3f"/></marker>
 <marker id="ar" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#b23b3b"/></marker>
 <marker id="ao" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L6,3 L0,6 z" fill="#b5651d"/></marker>
 <filter id="sh" x="-5%" y="-5%" width="115%" height="125%"><feDropShadow dx="0.8" dy="1" stdDeviation="0.8" flood-color="#000" flood-opacity="0.22"/></filter>
 <linearGradient id="gIn" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#e9f1fb"/><stop offset="1" stop-color="#d6e4f5"/></linearGradient>
 <linearGradient id="gMid" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff6e6"/><stop offset="1" stop-color="#fbe9c9"/></linearGradient>
 <linearGradient id="gOut" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#e8f5e9"/><stop offset="1" stop-color="#d0ead3"/></linearGradient>
 <linearGradient id="gBig" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#bcd3ee"/><stop offset="1" stop-color="#9fc0e6"/></linearGradient>
</defs>
<style>
 .panel{stroke:#444;stroke-width:0.7;stroke-dasharray:2.5 1.5}
 .ptitle{font-size:10px;font-weight:bold;fill:#111}
 .box{stroke:#2b2b2b;stroke-width:0.5}
 .obj{fill:#fff} .dec{fill:#fdf0d5} .ver{fill:#eaf3ea}
 .lab{font-size:9px;font-weight:bold;fill:#111}
 .txt{font-size:9px;fill:#222}
 .mono{font-family:Courier,monospace;font-size:9px;font-weight:bold;fill:#222}
 .num{font-size:9px;font-weight:bold;fill:#fff}
</style>''')
def T(x,y,s,cls="txt",extra=""): out.append(f'<text x="{x}" y="{y}" class="{cls}" {extra}>{s}</text>')
def box(x,y,w,h,kind="obj"): out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" class="box {kind}" filter="url(#sh)"/>')
def line(x1,y1,x2,y2,c="#2b2b2b",w=0.7,m=None,dash=None):
    out.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{c}" stroke-width="{w}" fill="none"'+(f' marker-end="url(#{m})"' if m else '')+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
def rect(x,y,w,h,fill,stroke="#666",sw=0.35,rx=0): out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def circ(x,y,r,fill,stroke="#2b2b2b",sw=0.5): out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def matrix(x,y,n,m,c,fillf):
    for i in range(n):
        for j in range(m): rect(x+j*c,y+i*c,c,c,fillf(i,j))
def numtitle(x,y,n,title):
    """numbered sub-stage title: a dark disc with the number, then the bold title"""
    circ(x+5,y-3.2,4.6,"#2b2b2b","#2b2b2b"); T(x+5,y,str(n),"num",'text-anchor="middle" font-size="7.5"'); T(x+12,y,title,"lab")

# ================= INPUT =================
out.append('<rect x="4" y="4" width="150" height="272" rx="5" fill="url(#gIn)" class="panel"/>')
T(79,15,"Input: the equation","ptitle",'text-anchor="middle"')
# (a) index statement
box(10,20,138,78); T(16,31,"Index statement","lab"); T(16,43,"C[i,k] += A[i,j]B[j,k]","mono")
random.seed(3); nz={(i,j) for i in range(8) for j in range(8) if random.random()<(0.55 if i<2 else 0.18)}
matrix(16,49,8,8,3.5,lambda i,j:"#1f4e9c" if (i,j) in nz else "#fff"); T(30,92,"A sparse","txt",'text-anchor="middle"')
T(47,68,"×","lab"); matrix(54,49,8,3,3.5,lambda i,j:"#d6e4f5"); T(59,92,"B","txt",'text-anchor="middle"')
T(68,68,"=","lab"); matrix(75,49,8,3,3.5,lambda i,j:"#f9dcc4"); T(80,92,"C","txt",'text-anchor="middle"')
T(92,58,"SpMV, SpMM,","txt"); T(92,69,"SDDMM,","txt"); T(92,80,"SpGEMM,","txt"); T(92,91,"GEMM, GEMV","txt")
# (b) block recurrence
box(10,104,138,74); T(16,115,"Block recurrence","lab"); T(16,127,"L[k,k] = chol(A[k,k])","mono")
bx,by,c=16,132,8
for i in range(4):
    for j in range(i+1):
        f="#9fc0e6" if (i,j)==(1,1) else "#d6e4f5" if j==1 and i>1 else "#f6c9a6" if (j>1 and i>=j) else "#eee"
        rect(bx+j*c,by+i*c,c,c,f)
line(bx+1*c+4,by+1*c+4,bx+1*c+4,by+3*c+2,"#1f4e9c",0.8,"ab"); line(bx+1*c+8,by+2*c+4,bx+2*c+3,by+2*c+4,"#b23b3b",0.8,"ar")
T(58,141,"panel k: factor,","txt"); T(58,152,"solve the column,","txt"); T(58,163,"update trailing blocks","txt"); T(58,174,"Cholesky, LU, TRSM","txt")
# (c) stencil
box(10,184,138,62); T(16,195,"Stencil equation","lab"); T(16,207,"u'[p] = Σ c_d·u[p+d]","mono")
sx,sy,c=16,212,6
for i in range(5):
    for j in range(5):
        f="#9fc0e6" if (i,j)==(2,2) else "#d6e4f5" if (abs(i-2)+abs(j-2)==1) else "#f0f0f0" if (i in (0,4) or j in (0,4)) else "#fff"
        rect(sx+j*c,sy+i*c,c,c,f)
T(54,224,"halo = the shift set","txt"); T(54,235,"heat, gray-scott, SWE","txt")
T(79,259,"derived: placement, routes,","txt",'text-anchor="middle" fill="#555"'); T(79,270,"colours, queues, protocol, CSL","txt",'text-anchor="middle" fill="#555"')
line(136,101,168,101,"#2b2b2b",1.4,"ak")

# ================= COMPILER (snake 1->7) =================
out.append('<rect x="162" y="4" width="254" height="272" rx="5" fill="url(#gMid)" class="panel"/>')
# the panel title names the parts in the colours of their outlines below
out.append('<text x="289" y="15" class="ptitle" text-anchor="middle"><tspan fill="#2f6f4e">front end §4</tspan> · <tspan fill="#b5651d">search §5</tspan> · <tspan fill="#1f4e9c">compiler §6</tspan> · <tspan fill="#2a7f3f">verify</tspan></text>')
L,R=170,296; BW=112; r1,r2,r3=26,96,162; BH=62
# part names (2026-12-01, Xulu): the stages are grouped into the parts the sections are named after -- stage 1 is the
# front end (Section 4), 2-3 the search (Section 5), 4-6 the compiler (Section 6), 7 the verification (Section 6.4).
# Each part is a dashed outline in its own colour with the part name on its upper edge; the stage boxes stay as they are.
PART = {"front": "#2f6f4e", "search": "#b5651d", "compiler": "#1f4e9c"}
def part_tag(x, y, name, col):
    rect(x, y - 7, 6 + len(name) * 5.1, 10, "#fff", col, 0.6, 2); T(x + 3, y + 0.5, name, "txt", f'fill="{col}" font-size="7.5" font-style="italic" font-weight="bold"')
g = 3   # gap between a stage box and its part outline
out.append(f'<rect x="{L-g}" y="{r1-g}" width="{BW+2*g}" height="{BH+2*g}" rx="4" fill="none" stroke="{PART["front"]}" stroke-width="0.8" stroke-dasharray="3 1.5"/>')
out.append(f'<rect x="{R-g}" y="{r1-g}" width="{BW+2*g}" height="{r2+BH-r1+2*g}" rx="4" fill="none" stroke="{PART["search"]}" stroke-width="0.8" stroke-dasharray="3 1.5"/>')
# the compiler is stages 4, 5 (left column, rows 2-3) and 6 (right column, row 3): an L-shaped outline
out.append(f'<path d="M{L-g},{r2-g} H{L+BW+g} V{r3-g} H{R+BW+g} V{r3+BH+g} H{L-g} Z" fill="none" stroke="{PART["compiler"]}" stroke-width="0.8" stroke-dasharray="3 1.5"/>')

# 1 block DAG (L,r1)
box(L,r1,BW,BH); numtitle(L+4,r1+11,1,"Block DAG")
L0=[(L+16,r1+28),(L+34,r1+28),(L+52,r1+28),(L+70,r1+28)]; L1=[(L+25,r1+46),(L+61,r1+46)]
for (x,y) in L0: circ(x,y,5,"#fff"); T(x,y+3,"×","txt",'text-anchor="middle" font-size="8"')
for (x,y) in L1: circ(x,y,5,"#f9dcc4"); T(x,y+3,"+","txt",'text-anchor="middle" font-size="8"')
for k,(x,y) in enumerate(L0): tx,ty=L1[k//2]; line(x,y+5,tx,ty-5,"#555",0.5)
circ(L+90,r1+28,5,"#eee","#bbb"); T(L+90,r1+31,"∅","txt",'text-anchor="middle" font-size="8" fill="#999"')
T(L+6,r1+58,"ops on nonzero blocks","txt")
# 2 identity closure (R,r1)
box(R,r1,BW,BH,"dec"); numtitle(R+4,r1+11,2,"Identity closure")
out.append(f'<rect x="{R+6}" y="{r1+16}" width="{BW-12}" height="30" rx="4" fill="none" stroke="#b5651d" stroke-width="0.6" stroke-dasharray="1.8 1.2"/>')
def tree(x,y,shape):
    if shape=="chain":
        circ(x,y,3.2,"#f9dcc4");
        for dx in (-6,6): line(x,y+3,x+dx,y+11,"#555",0.5); rect(x+dx-2.5,y+11,5,4,"#1f4e9c","#1f4e9c")
    elif shape=="bin":
        circ(x,y,3.2,"#f9dcc4")
        for dx in (-9,9):
            line(x,y+3,x+dx,y+8,"#555",0.5); circ(x+dx,y+9,2.3,"#f9dcc4")
            for d2 in (-4,4): line(x+dx,y+11,x+dx+d2,y+15,"#555",0.5); rect(x+dx+d2-1.5,y+15,3,3,"#1f4e9c","#1f4e9c")
    else:
        circ(x,y,3.2,"#d6e4f5"); line(x,y+3,x,y+9,"#555",0.5); rect(x-7,y+10,6,4,"#1f4e9c","#1f4e9c"); rect(x+1,y+10,6,4,"#1f4e9c","#1f4e9c")
tree(R+20,r1+24,"chain"); tree(R+53,r1+24,"bin"); tree(R+86,r1+24,"T")
T(R+20,r1+53,"chain","txt",'text-anchor="middle"'); T(R+53,r1+53,"binary","txt",'text-anchor="middle"'); T(R+86,r1+53,"SUMMA","txt",'text-anchor="middle"')
# 3 cost model (R,r2)
box(R,r2,BW,BH,"dec"); numtitle(R+4,r2+11,3,"Cost model")
cx,cy=R+52,r2+48; line(cx,cy,cx,cy-30,"#555",0.5); line(cx,cy,cx+46,cy,"#555",0.5); line(cx,cy,cx+43,cy-27,"#bbb",0.5,None,"1.5 1")
for (px,py) in [(6,-4),(14,-9),(22,-13),(30,-19),(36,-22),(42,-27)]: circ(cx+px,cy+py,1.4,"#1f4e9c","#1f4e9c")
T(cx+23,cy+9,"model","txt",'text-anchor="middle"'); T(cx+3,cy-24,"CS-3","txt")
T(R+6,r2+29,"constants","txt"); T(R+6,r2+40,"from","txt"); T(R+6,r2+51,"packages","txt")
# 4 mapping & lowering (L,r2)
box(L,r2,BW,BH,"dec"); numtitle(L+4,r2+11,4,"Mapping, lowering")
gx,gy,c=L+6,r2+16,7
for i in range(4):
    for j in range(4): rect(gx+j*c,gy+i*c,c,c,"#fff","#888")
rect(gx+1*c,gy+1*c,c,c,"#f9dcc4","#888")
line(gx+1.5*c,gy+1.5*c,gx+4*c-1,gy+1.5*c,"#1f4e9c",0.9,"ab"); line(gx+1.5*c,gy+1.5*c,gx+1,gy+1.5*c,"#1f4e9c",0.9,"ab"); line(gx+1.5*c,gy+1.5*c,gx+1.5*c,gy+4*c-1,"#2a7f3f",0.9,"ag")
for k,(col,nm) in enumerate((("#1f4e9c","colour"),("#2a7f3f","queue"),("#b23b3b","segment"),("#b5651d","relay"))): rect(L+42,r2+15+k*9,6,5,col,col,0,1); T(L+51,r2+20+k*9,nm,"txt")
T(L+6,r2+58,"21 colours, 6 queues","txt")
# 5 carrier (L,r3)
box(L,r3,BW,BH); numtitle(L+4,r3+11,5,"Carrier")
for k in range(11): rect(L+8,r3+16+k*3,20,2,"#bbb","#bbb",0)
T(L+18,r3+58,"∝ n²","txt",'text-anchor="middle"')
T(L+38,r3+38,"vs","lab")
sx,sy=L+72,r3+33
for ang in (90,210,330): circ(sx+11*math.cos(math.radians(ang)),sy-11*math.sin(math.radians(ang)),3.5,"#f9dcc4")
out.append(f'<circle cx="{sx}" cy="{sy}" r="11" fill="none" stroke="#555" stroke-width="0.5" stroke-dasharray="1.2 1.2"/>')
T(sx,r3+58,"role: ∝ 1","txt",'text-anchor="middle"')
# 6 tile kernels (R,r3)
box(R,r3,BW,BH); numtitle(R+4,r3+11,6,"Tile kernels")
rect(R+6,r3+17,30,12,"#fff","#2b2b2b",0.5,2); T(R+21,r3+26,"Spec","txt",'text-anchor="middle"')
line(R+37,r3+23,R+43,r3+23,"#2b2b2b",0.7,"ak")
rect(R+45,r3+15,56,20,"#f3f3f3","#2b2b2b",0.5,2); T(R+48,r3+23,"for k&lt;nnz:","mono",'font-size="7.5"'); T(R+48,r3+32,"  @fmacs","mono",'font-size="7.5"')
for k,f in enumerate(("csr","coo","ell","dia","+")): rect(R+6+k*19,r3+40,17,11,"#d6e4f5" if k<4 else "#fdf0d5","#888",0.4,2); T(R+14.5+k*19,r3+48,f,"txt",'text-anchor="middle"')
T(R+6,r3+58,"+ semantics, cost","txt")
# 7 verify strip
VY=231
out.append(f'<rect x="{L-g}" y="{VY-g}" width="{BW*2+8+2*g}" height="{18+2*g}" rx="4" fill="none" stroke="#2a7f3f" stroke-width="0.8" stroke-dasharray="3 1.5"/>')
box(L,VY,BW*2+8,18,"ver"); numtitle(L+4,VY+11,7,"Verify:")
x=L+48
for k,nm in enumerate(("numpy","ISA exec.","DMA mirror","lint")):
    circ(x,VY+8,3.2,"#2a7f3f","#2a7f3f"); T(x+5,VY+11,nm,"txt"); x+= 5+len(nm)*4.6+6
# arrows of the snake
line(L+BW-8,r1+31,R-1,r1+31,"#2b2b2b",0.9,"ak")           # 1 -> 2
line(R+BW/2,r1+BH-6,R+BW/2,r2-1,"#2b2b2b",0.9,"ak")       # 2 -> 3
line(R+8,r2+31,L+BW+1,r2+31,"#2b2b2b",0.9,"ak")           # 3 -> 4
line(L+BW/2,r2+BH-6,L+BW/2,r3-1,"#2b2b2b",0.9,"ak")       # 4 -> 5
line(L+BW-8,r3+31,R-1,r3+31,"#2b2b2b",0.9,"ak")           # 5 -> 6
line(R+BW/2,r3+BH-6,R+BW/2,VY-g-1,"#2b2b2b",0.9,"ak")        # 6 -> 7
T(289,266,"every arrow passes through 7","txt",'text-anchor="middle" fill="#555"')
line(398,87,428,87,"#2b2b2b",1.4,"ak")

# ================= OUTPUT =================
out.append('<rect x="424" y="4" width="76" height="272" rx="5" fill="url(#gOut)" class="panel"/>')
T(462,15,"Output","ptitle",'text-anchor="middle"')
box(430,20,64,108); T(436,31,"Package","lab")
for k,(col) in enumerate(("#fff","#fff","#eaf3ea")):
    x=436+k*18; out.append(f'<path d="M{x},36 L{x+11},36 L{x+14},39 L{x+14},52 L{x},52 z" fill="{col}" stroke="#2b2b2b" stroke-width="0.5"/>')
for k,t in enumerate(("layout.csl","pe.csl ×4","stores","run.py")): T(436,66+k*11,t,"txt")
T(436,114,"one per","txt"); T(436,125,"design point","txt")
T(462,150,"run.py:","txt",'text-anchor="middle"'); T(462,161,"CS-3 cycles","txt",'text-anchor="middle"')
# calibration feedback: run.py cycles -> 3 cost model constants
out.append(f'<path d="M462,141 L462,{r2+45} L{R+BW+1},{r2+45}" stroke="#b5651d" stroke-width="0.9" fill="none" stroke-dasharray="2.5 1.5" marker-end="url(#ao)"/>')

# banner + legend
out.append('<rect x="4" y="282" width="496" height="15" rx="3" fill="url(#gBig)" stroke="#2b2b2b" stroke-width="0.5"/>')
T(252,292.5,"The author writes the equation; the search closes six identities; the hardware calibrates the cost model.","lab",'text-anchor="middle"')
out.append('<g transform="translate(4,302)">'
 '<rect x="2" y="2" width="8" height="7" class="box obj"/><text x="13" y="9" class="txt">object handed on</text>'
 '<rect x="92" y="2" width="8" height="7" class="box dec"/><text x="103" y="9" class="txt">decision by search / allocation</text>'
 '<rect x="240" y="2" width="8" height="7" class="box ver"/><text x="251" y="9" class="txt">verification / measurement</text>'
 '<line x1="372" y1="5.5" x2="392" y2="5.5" stroke="#b5651d" stroke-width="0.9" stroke-dasharray="2.5 1.5"/><text x="396" y="9" class="txt">cycles → constants</text></g>')
out.append('</svg>')
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fig','fig1_pipeline.svg'),'w').write("\n".join(out))
