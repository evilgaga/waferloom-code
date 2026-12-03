"""paper/make_fig5.py -- draws paper/fig/fig5_lowering.svg (Section 6.1, the lowerings) in POINTS at print size:
504 pt wide (= \\textwidth), fonts at the printed size (9 pt body, ACM sigconf).
Content: the same two broadcasts on one line of four PEs (step 1 from PE 0, step 2 from PE 2) drawn under three
lowerings, relay (store-and-forward, every hop re-sent by the PE's program, two colours by parity), segments (one
static pass-through route and one colour per message, held in a switch position) and ring (one colour for the
axis, a four-position ring per router, an advance at the close of every stream).  Each panel reports its hops,
colours and positions in one line.  No cycle numbers.
Conventions follow make_fig3.py / make_fig4.py (pt canvas, markerUnits=userSpaceOnUse arrows, soft shadows, muted
palette, legend).
    python paper/make_fig5.py
    rsvg-convert -f pdf -o paper/fig/fig5_lowering.pdf paper/fig/fig5_lowering.svg
    rsvg-convert -z 2 -o paper/fig/fig5_lowering.png paper/fig/fig5_lowering.svg"""
import os
out = []; W, H = 504, 184
F = 9
# palette (muted, as in Figures 1, 3 and 4)
C1, LC1 = "#1f4e9c", "#c9d9ef"      # colour 1
C2, LC2 = "#b5651d", "#f3cfa6"      # colour 2
C3, LC3 = "#2a7f3f", "#cfe8d3"      # colour 3 (segments: one per message)
DARK = "#2b2b2b"
PEF, PES = "#f4f4f4", "#555"        # PE box
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="{F}">')
out.append(f'''<defs>
 <marker id="a1" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="{C1}"/></marker>
 <marker id="a2" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="{C2}"/></marker>
 <marker id="a3" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="{C3}"/></marker>
 <marker id="ak" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="{DARK}"/></marker>
 <filter id="sh" x="-5%" y="-5%" width="115%" height="125%"><feDropShadow dx="0.8" dy="1" stdDeviation="0.8" flood-color="#000" flood-opacity="0.22"/></filter>
 <linearGradient id="gBg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fbfbfb"/><stop offset="1" stop-color="#f1f1f1"/></linearGradient>
</defs>
<style>
 .panel{{stroke:#444;stroke-width:0.7;stroke-dasharray:2.5 1.5}}
 .lab{{font-size:9px;font-weight:bold;fill:#111}}
 .txt{{font-size:9px;fill:#222}}
 .dim{{font-size:9px;fill:#555}}
 .sm{{font-size:8px;fill:#333}}
 .mono{{font-family:Courier,monospace;font-size:8px;fill:#222}}
</style>''')
def T(x, y, s, cls="txt", extra=""): out.append(f'<text x="{x}" y="{y}" class="{cls}" {extra}>{s}</text>')
def line(x1, y1, x2, y2, c=DARK, w=0.7, m=None, dash=None):
    out.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{c}" stroke-width="{w}" fill="none"' + (f' marker-end="url(#{m})"' if m else '') + (f' stroke-dasharray="{dash}"' if dash else '') + '/>')
def rect(x, y, w, h, fill, stroke="#666", sw=0.35, rx=0, shadow=False):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"' + (' filter="url(#sh)"' if shadow else '') + '/>')
def circ(cx, cy, r, fill, stroke="#555", sw=0.4):
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

# ---------------------------------------------------------------- geometry
PW, GAP = 160, 6
PX = [6, 6 + PW + GAP, 6 + 2 * (PW + GAP)]          # panel x origins
BW, BH, PITCH = 20, 16, 38                           # PE box and pitch
BX = [14, 14 + PITCH, 14 + 2 * PITCH, 14 + 3 * PITCH]   # box x inside a panel
Y1, Y2 = 42, 106                                     # top of the PE boxes, step 1 and step 2
SRC = [0, 2]                                         # source PE of step 1 and step 2

for px, title in zip(PX, ("relay", "segments", "ring")):
    rect(px, 4, PW, H - 32, "url(#gBg)", "#444", 0.7, 5)
    out[-1] = out[-1].replace('stroke-width="0.7"', 'stroke-width="0.7" class="panel"')
    T(px + PW / 2, 17, title, "lab", 'text-anchor="middle"')

def boxes(px, y, src):
    for i, bx in enumerate(BX):
        rect(px + bx, y, BW, BH, PEF if i != src else "#e2e2e2", PES, 0.6, 2, shadow=True)
        T(px + bx + BW / 2, y + 11, f"PE {i}", "sm", 'text-anchor="middle"' + (' font-weight="bold"' if i == src else ''))

def hop(px, y, i, j, col, mk):
    """one arrow from box i to box j (adjacent), on the box mid line"""
    cy = y + BH / 2
    if j > i: line(px + BX[i] + BW + 1, cy, px + BX[j] - 1, cy, col, 1.1, mk)
    else: line(px + BX[i] - 1, cy, px + BX[j] + BW + 1, cy, col, 1.1, mk)

def through(px, y, src, col, mk):
    """pass-through stream: one line from the source to both ends, drawn behind the boxes"""
    cy = y + BH / 2
    line(px + BX[src] + BW / 2, cy, px + BX[3] + BW + 4, cy, col, 1.4, mk)
    if src > 0: line(px + BX[src] + BW / 2, cy, px + BX[0] - 4, cy, col, 1.4, mk)

def deliver(px, y, col, skip=()):
    """a small tick under every PE that receives (delivery to the program)"""
    for i, bx in enumerate(BX):
        if i in skip: continue
        line(px + bx + BW / 2, y + BH + 1, px + bx + BW / 2, y + BH + 7, col, 0.9, None)
        circ(px + bx + BW / 2, y + BH + 8.5, 1.6, col, col, 0)

def resend(px, y, i):
    """relay: the PE's program re-sends (a dark post mark in the box corner)"""
    rect(px + BX[i] + BW - 5, y + 2, 3, 5, DARK, DARK, 0)

def dial(px, y, i, pos, col):
    """ring: the four switch positions of this router, the active one filled"""
    cx, cy = px + BX[i] + BW / 2, y + BH + 9
    for k, (dx, dy) in enumerate(((0, -3), (3, 0), (0, 3), (-3, 0))):
        circ(cx + dx, cy + dy, 1.3, col if k == pos else "#fff", col, 0.5)

def steplabel(px, y, s, src):
    T(px + 8, y - 5, f"step {s}, source PE {src}", "sm")

# ---------------------------------------------------------------- panel 1: relay
px = PX[0]
for y, src, s in ((Y1, SRC[0], 1), (Y2, SRC[1], 2)):
    steplabel(px, y, s, src)
    # hops east then west; colour alternates with the parity of the sender
    order = [(src + k, src + k + 1) for k in range(3 - src)] + [(src - k, src - k - 1) for k in range(src)]
    for (i, j) in order:
        col, mk = (C1, "a1") if i % 2 == 0 else (C2, "a2")
        hop(px, y, i, j, col, mk)
    boxes(px, y, src)
    for i in range(4):
        if i != src and i not in (0, 3): resend(px, y, i)
        if src == 2 and i == 1: pass
    # sub-step numbers under the arrows
    for k, (i, j) in enumerate(order):
        d = abs(j - src)
        mid = px + (BX[i] + BX[j]) / 2 + BW / 2
        T(mid, y + BH + 9, f"hop {d}", "sm", 'text-anchor="middle"')
T(px + PW / 2, H - 42, "3 hops = 3 sub-steps per broadcast", "sm", 'text-anchor="middle"')
T(px + PW / 2, H - 33, "2 colours for the line, one per parity", "sm", 'text-anchor="middle"')

# ---------------------------------------------------------------- panel 2: segments
px = PX[1]
for y, src, s, col, mk in ((Y1, SRC[0], 1, C1, "a1"), (Y2, SRC[1], 2, C3, "a3")):
    steplabel(px, y, s, src)
    through(px, y, src, col, mk)
    boxes(px, y, src)
    deliver(px, y, col, skip=(src,))
    T(px + PW - 8, y - 5, f"colour {1 if s == 1 else 2}, pos. 0", "sm", 'text-anchor="end"')
T(px + PW / 2, H - 42, "1 pass-through stream per message", "sm", 'text-anchor="middle"')
T(px + PW / 2, H - 33, "1 colour per message, 1 position each", "sm", 'text-anchor="middle"')

# ---------------------------------------------------------------- panel 3: ring
px = PX[2]
for y, src, s, pos in ((Y1, SRC[0], 1, 0), (Y2, SRC[1], 2, 1)):
    steplabel(px, y, s, src)
    through(px, y, src, C1, "a1")
    boxes(px, y, src)
    for i in range(4): dial(px, y, i, pos, C1)
    T(px + PW - 8, y - 5, f"colour 1, pos. {pos}", "sm", 'text-anchor="end"')
# the advance between the two streams
ay = 81
T(px + PW / 2, ay - 3, "stream 1 closes with an ADV", "sm", 'text-anchor="middle"')
line(px + 14, ay, px + PW - 14, ay, DARK, 0.6, "ak", dash="2 1.5")
T(px + PW / 2, ay + 9, "every router moves one position", "sm", 'text-anchor="middle"')
T(px + PW / 2, H - 42, "1 colour for the axis, every line at once", "sm", 'text-anchor="middle"')
T(px + PW / 2, H - 33, "4 positions per router, reused in a ring", "sm", 'text-anchor="middle"')

# ---------------------------------------------------------------- legend
LY = H - 8
out.append(f'<g transform="translate(10,{LY})">'
 f'<path d="M0,-3.5 L14,-3.5" stroke="{C1}" stroke-width="1.2" marker-end="url(#a1)"/><text x="18" y="0" class="txt">colour 1</text>'
 f'<path d="M58,-3.5 L72,-3.5" stroke="{C2}" stroke-width="1.2" marker-end="url(#a2)"/><text x="76" y="0" class="txt">colour 2</text>'
 f'<path d="M116,-3.5 L130,-3.5" stroke="{C3}" stroke-width="1.2" marker-end="url(#a3)"/><text x="134" y="0" class="txt">colour 3</text>'
 f'<rect x="176" y="-7" width="3" height="6" fill="{DARK}"/><text x="183" y="0" class="txt">re-send by the program</text>'
 f'<circle cx="284" cy="-3.5" r="1.8" fill="{C1}"/><text x="290" y="0" class="txt">delivery to the program</text>'
 f'<circle cx="396" cy="-6.5" r="1.3" fill="{C1}" stroke="{C1}" stroke-width="0.5"/><circle cx="399" cy="-3.5" r="1.3" fill="#fff" stroke="{C1}" stroke-width="0.5"/><circle cx="396" cy="-0.5" r="1.3" fill="#fff" stroke="{C1}" stroke-width="0.5"/><circle cx="393" cy="-3.5" r="1.3" fill="#fff" stroke="{C1}" stroke-width="0.5"/>'
 f'<text x="404" y="0" class="txt">switch position (ring)</text>'
 '</g>')
out.append('</svg>')
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig', 'fig5_lowering.svg'), 'w').write("\n".join(o for o in out if o != ''))
