"""paper/make_fig3.py -- draws paper/fig/fig3_frontends.svg (Section 4, the three front ends) in POINTS at print
size: the canvas is 504 pt wide (= \\textwidth), every font is the printed size (body 9 pt, ACM sigconf).
Left: the three input forms as pictograms.  Middle: the one block DAG with homes on a 2x2 PE grid (the running
example of Section 3, panel 1 of Figure 2).  Right: the three properties Sections 5 and 6 rest on.
Conventions follow make_fig1.py (pt canvas, fixed arrow heads, soft shadows, muted palette, legend).
    python paper/make_fig3.py
    rsvg-convert -f pdf -o paper/fig/fig3_frontends.pdf paper/fig/fig3_frontends.svg
    rsvg-convert -z 2 -o paper/fig/fig3_frontends.png paper/fig/fig3_frontends.svg"""
import os, random
out = []; W, H = 504, 196
F = 9
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="{F}">')
out.append('''<defs>
 <marker id="ak" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L6,3 L0,6 z" fill="#2b2b2b"/></marker>
 <marker id="ab" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#1f4e9c"/></marker>
 <marker id="ar" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#b23b3b"/></marker>
 <marker id="ag" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#2a7f3f"/></marker>
 <filter id="sh" x="-5%" y="-5%" width="115%" height="125%"><feDropShadow dx="0.8" dy="1" stdDeviation="0.8" flood-color="#000" flood-opacity="0.22"/></filter>
 <linearGradient id="gIn" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#e9f1fb"/><stop offset="1" stop-color="#d6e4f5"/></linearGradient>
 <linearGradient id="gMid" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff6e6"/><stop offset="1" stop-color="#fbe9c9"/></linearGradient>
 <linearGradient id="gOut" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#e8f5e9"/><stop offset="1" stop-color="#d0ead3"/></linearGradient>
</defs>
<style>
 .panel{stroke:#444;stroke-width:0.7;stroke-dasharray:2.5 1.5}
 .ptitle{font-size:10px;font-weight:bold;fill:#111}
 .box{stroke:#2b2b2b;stroke-width:0.5}
 .obj{fill:#fff}
 .lab{font-size:9px;font-weight:bold;fill:#111}
 .txt{font-size:9px;fill:#222}
 .dim{font-size:9px;fill:#555}
 .mono{font-family:Courier,monospace;font-size:9px;font-weight:bold;fill:#222}
 .num{font-size:9px;font-weight:bold;fill:#fff}
</style>''')
def T(x, y, s, cls="txt", extra=""): out.append(f'<text x="{x}" y="{y}" class="{cls}" {extra}>{s}</text>')
def box(x, y, w, h, kind="obj"): out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" class="box {kind}" filter="url(#sh)"/>')
def line(x1, y1, x2, y2, c="#2b2b2b", w=0.7, m=None, dash=None):
    out.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{c}" stroke-width="{w}" fill="none"' + (f' marker-end="url(#{m})"' if m else '') + (f' stroke-dasharray="{dash}"' if dash else '') + '/>')
def rect(x, y, w, h, fill, stroke="#666", sw=0.35, rx=0): out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def circ(x, y, r, fill, stroke="#2b2b2b", sw=0.5): out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def matrix(x, y, n, m, c, fillf):
    for i in range(n):
        for j in range(m): rect(x + j * c, y + i * c, c, c, fillf(i, j))
def numtitle(x, y, n, title):
    circ(x + 5, y - 3.2, 4.6, "#2b2b2b", "#2b2b2b"); T(x + 5, y, str(n), "num", 'text-anchor="middle" font-size="7.5"'); T(x + 12, y, title, "lab")

BLUE, LBLUE, ORANGE, LORANGE, GREY = "#1f4e9c", "#d6e4f5", "#b5651d", "#f9dcc4", "#eee"
PT, PB = 4, 170          # panel top / bottom
# ================= LEFT: the three forms =================
out.append(f'<rect x="4" y="{PT}" width="166" height="{PB - PT}" rx="5" fill="url(#gIn)" class="panel"/>')
T(87, 15, "Three forms", "ptitle", 'text-anchor="middle"')
BY = [20, 70, 120]; BH = 46
# (a) index statement
box(10, BY[0], 154, BH); T(16, BY[0] + 11, "(1) Index statement", "lab"); T(16, BY[0] + 22, "C[i,k] += A[i,j]B[j,k]", "mono")
random.seed(3); nz = {(i, j) for i in range(6) for j in range(6) if random.random() < (0.6 if i < 2 else 0.2)}
matrix(16, BY[0] + 26, 6, 6, 3, lambda i, j: BLUE if (i, j) in nz else "#fff")
T(38, BY[0] + 33, "×", "lab"); matrix(46, BY[0] + 26, 6, 2, 3, lambda i, j: LBLUE)
T(56, BY[0] + 33, "=", "lab"); matrix(64, BY[0] + 26, 6, 2, 3, lambda i, j: LORANGE)
T(84, BY[0] + 33, "cuts, coordinates,", "dim"); T(84, BY[0] + 43, "reduction tree", "dim")
# (b) block recurrence
box(10, BY[1], 154, BH); T(16, BY[1] + 11, "(2) Block recurrence", "lab"); T(16, BY[1] + 22, "for k, chol, trsm, gemm", "mono")
bx, by, c = 16, BY[1] + 25, 5
for i in range(4):
    for j in range(i + 1):
        f = "#9fc0e6" if (i, j) == (1, 1) else LBLUE if j == 1 and i > 1 else "#f6c9a6" if (j > 1 and i >= j) else GREY
        rect(bx + j * c, by + i * c, c, c, f)
line(bx + 1 * c + 2.5, by + 1 * c + 2.5, bx + 1 * c + 2.5, by + 3 * c + 2, BLUE, 0.8, "ab"); line(bx + 1 * c + 5, by + 2 * c + 2.5, bx + 2 * c + 3, by + 2 * c + 2.5, "#b23b3b", 0.8, "ar")
T(84, BY[1] + 33, "loops over blocks,", "dim"); T(84, BY[1] + 43, "placement family", "dim")
# (c) stencil
box(10, BY[2], 154, BH); T(16, BY[2] + 11, "(3) Stencil equation", "lab"); T(16, BY[2] + 22, "u'[p] = Σ c_d·u[p+d]", "mono")
sx, sy, c = 16, BY[2] + 25, 4
for i in range(5):
    for j in range(5):
        f = "#9fc0e6" if (i, j) == (2, 2) else LBLUE if (abs(i - 2) + abs(j - 2) == 1) else "#f0f0f0" if (i in (0, 4) or j in (0, 4)) else "#fff"
        rect(sx + j * c, sy + i * c, c, c, f)
T(84, BY[2] + 33, "fields, radius,", "dim"); T(84, BY[2] + 43, "boundary, phases", "dim")
# arrows into the middle (they may start inside the boxes)
for y in (BY[0] + 23, BY[1] + 23, BY[2] + 23): line(156, y, 183, 95, "#2b2b2b", 0.9, "ak")

# ================= MIDDLE: one block DAG with homes =================
MX, MW = 176, 154
out.append(f'<rect x="{MX}" y="{PT}" width="{MW}" height="{PB - PT}" rx="5" fill="url(#gMid)" class="panel"/>')
T(MX + MW / 2, 15, "One block DAG with homes", "ptitle", 'text-anchor="middle"')
box(MX + 8, 20, MW - 16, 142)
numtitle(MX + 12, 31, 1, "Block DAG")
# the DAG: four products (at the owners of the A blocks), two adds; inputs below
gx, gy, cell = MX + 24, 50, 44                     # 2x2 PE grid
for i in range(2):
    for j in range(2): rect(gx + j * cell, gy + i * cell, cell, cell, "#fff", "#888", 0.5)
T(gx - 3, gy + cell / 2 + 3, "i=0", "dim", 'text-anchor="end"'); T(gx - 3, gy + 1.5 * cell + 3, "i=1", "dim", 'text-anchor="end"')
T(gx + cell / 2, gy - 3, "j=0", "dim", 'text-anchor="middle"'); T(gx + 1.5 * cell, gy - 3, "j=1", "dim", 'text-anchor="middle"')
def pe_contents(i, j):
    x, y = gx + j * cell, gy + i * cell
    # A block (blue sparse), product node, partial (orange); B block in row 0 only
    rect(x + 4, y + 20, 9, 9, BLUE, BLUE, 0); T(x + 8.5, y + 37, "A", "dim", 'text-anchor="middle" font-size="7.5"')
    if i == 0: rect(x + 17, y + 4, 9, 6, LBLUE, "#888", 0.35); T(x + 21.5, y + 16 - 1, "B", "dim", 'text-anchor="middle" font-size="7.5"')
    circ(x + 22, y + 24, 4.5, "#fff"); T(x + 22, y + 27, "×", "txt", 'text-anchor="middle" font-size="8"')
    line(x + 13, y + 24, x + 17, y + 24, "#555", 0.5)
    rect(x + 31, y + 20, 9, 9, LORANGE, "#888", 0.35); T(x + 35.5, y + 37, "P", "dim", 'text-anchor="middle" font-size="7.5"')
    line(x + 26.5, y + 24, x + 30, y + 24, "#555", 0.5)
# messages (drawn first, so the nodes sit on top of the casts): B_j down its column (blue), P_i1 to P_i0 (red) with the add at the receiver
for j in range(2):
    x = gx + j * cell + 21.5; line(x, gy + 11, x, gy + cell + 2, BLUE, 1.0, "ab")
for i in range(2):
    y = gy + i * cell + 24.5; line(gx + cell + 31, y + 5, gx + 41, y + 5, "#b23b3b", 1.0, "ar")
    circ(gx + 35.5, y - 11, 3.2, LORANGE); T(gx + 35.5, y - 8.5, "+", "txt", 'text-anchor="middle" font-size="7"')
for i in range(2):
    for j in range(2): pe_contents(i, j)
T(gx + cell, gy + 2 * cell + 10, "home(A<tspan baseline-shift=\"sub\" font-size=\"7\">ij</tspan>) = (i, j)", "txt", 'text-anchor="middle"')
T(gx + cell, gy + 2 * cell + 21, "home(B<tspan baseline-shift=\"sub\" font-size=\"7\">j</tspan>) = (0, j)", "txt", 'text-anchor="middle"')
line(MX + MW - 10, 95, MX + MW + 12, 95, "#2b2b2b", 1.4, "ak")

# ================= RIGHT: the three properties =================
RX, RW = 338, 162
out.append(f'<rect x="{RX}" y="{PT}" width="{RW}" height="{PB - PT}" rx="5" fill="url(#gOut)" class="panel"/>')
T(RX + RW / 2, 15, "Three properties", "ptitle", 'text-anchor="middle"')
RY = [20, 70, 120]
def pe(x, y, s=12, fill="#fff"): rect(x, y, s, s, fill, "#888", 0.5)
# P1: every block has a home
box(RX + 8, RY[0], RW - 16, BH); numtitle(RX + 12, RY[0] + 11, 1, "Every block has a home")
x, y = RX + 16, RY[0] + 19
rect(x, y + 4, 9, 9, BLUE, BLUE, 0); line(x + 11, y + 8.5, x + 25, y + 8.5, "#2b2b2b", 0.7, "ak")
for i in range(2):
    for j in range(2): pe(x + 27 + j * 12, y + 2 + i * 12, 12, "#fff" if (i, j) != (1, 0) else LBLUE)
T(x + 60, RY[0] + 28, "block → PE,", "txt"); T(x + 60, RY[0] + 39, "by coordinates", "txt")
# P2: an operation runs at the home of its output
box(RX + 8, RY[1], RW - 16, BH); numtitle(RX + 12, RY[1] + 11, 2, "Operation at output's home")
x, y = RX + 16, RY[1] + 19
for i in range(2):
    for j in range(2): pe(x + j * 14, y + i * 14, 14, "#fff")
rect(x + 14 + 8.5, y + 14 + 2.5, 3.5, 3.5, LORANGE, "#888", 0.3)
circ(x + 14 + 5, y + 14 + 7, 3.6, "#fff"); T(x + 14 + 5, y + 14 + 9.5, "×", "txt", 'text-anchor="middle" font-size="7.5"')
T(x + 38, RY[1] + 28, "owner computes,", "txt"); T(x + 38, RY[1] + 39, "work follows the output", "txt")
# P3: a message where the homes differ
box(RX + 8, RY[2], RW - 16, BH); numtitle(RX + 12, RY[2] + 11, 3, "Message where homes differ")
x, y = RX + 16, RY[2] + 19
pe(x, y + 2, 14, "#fff"); pe(x + 24, y + 2, 14, "#fff")
rect(x + 2.5, y + 6.5, 5, 5, LBLUE, "#888", 0.35); circ(x + 31, y + 9, 3.6, "#fff"); T(x + 31, y + 11.5, "×", "txt", 'text-anchor="middle" font-size="7.5"')
line(x + 8, y + 9, x + 26, y + 9, BLUE, 1.0, "ab")
T(x + 48, RY[2] + 28, "operand elsewhere", "txt"); T(x + 48, RY[2] + 39, "⇒ a send, derived", "txt")

# legend
out.append(f'<g transform="translate(4,{PB + 6})">'
 f'<rect x="2" y="2" width="8" height="7" fill="{BLUE}"/><text x="13" y="9" class="txt">sparse block</text>'
 f'<rect x="76" y="2" width="8" height="7" fill="{LBLUE}" stroke="#888" stroke-width="0.35"/><text x="87" y="9" class="txt">dense block</text>'
 f'<rect x="148" y="2" width="8" height="7" fill="{LORANGE}" stroke="#888" stroke-width="0.35"/><text x="159" y="9" class="txt">partial / output</text>'
 f'<line x1="236" y1="5.5" x2="256" y2="5.5" stroke="{BLUE}" stroke-width="1" marker-end="url(#ab)"/><text x="260" y="9" class="txt">operand cast</text>'
 f'<line x1="326" y1="5.5" x2="346" y2="5.5" stroke="#b23b3b" stroke-width="1" marker-end="url(#ar)"/><text x="350" y="9" class="txt">partial to its holder</text>'
 '<rect x="446" y="1" width="9" height="9" fill="#fff" stroke="#888" stroke-width="0.5"/><text x="459" y="9" class="txt">PE</text></g>')
out.append('</svg>')
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig', 'fig3_frontends.svg'), 'w').write("\n".join(o for o in out if o != ''))
