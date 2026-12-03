"""paper/make_fig4.py -- draws paper/fig/fig4_cost.svg (Section 5.4, the cost model) in POINTS at print size:
504 pt wide (= \\textwidth), fonts at the printed size (9 pt body, ACM sigconf).
Content: the timeline of two PEs, a sender and a receiver, across two steps.  Bars for tile work, small marks for
task posts, a hatched wait segment (SEG), one message drawn as a link-occupancy band (words x per-word time) with the
endpoint cost at both ends, a contention gap where a second message holds the link first, and a fused add riding on
the receive.  Every cost term of cost_dag.simulate() is one colour of the legend.  No cycle numbers.
Conventions follow make_fig1.py / make_fig3.py (pt canvas, markerUnits=userSpaceOnUse arrows, soft shadows, muted
palette, legend).
    python paper/make_fig4.py
    rsvg-convert -f pdf -o paper/fig/fig4_cost.pdf paper/fig/fig4_cost.svg
    rsvg-convert -z 2 -o paper/fig/fig4_cost.png paper/fig/fig4_cost.svg"""
import os
out = []; W, H = 504, 172
F = 9
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="{F}">')
out.append('''<defs>
 <marker id="ak" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L6,3 L0,6 z" fill="#2b2b2b"/></marker>
 <marker id="ao" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#b5651d"/></marker>
 <marker id="ag" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#2a7f3f"/></marker>
 <filter id="sh" x="-5%" y="-5%" width="115%" height="125%"><feDropShadow dx="0.8" dy="1" stdDeviation="0.8" flood-color="#000" flood-opacity="0.22"/></filter>
 <pattern id="hatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="4" height="4" fill="#f1f1f1"/><line x1="0" y1="0" x2="0" y2="4" stroke="#8a8a8a" stroke-width="1"/></pattern>
 <pattern id="hatch2" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)"><rect width="4" height="4" fill="#e6e6e6"/><line x1="0" y1="0" x2="0" y2="4" stroke="#9a9a9a" stroke-width="0.8"/></pattern>
 <linearGradient id="gBg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fbfbfb"/><stop offset="1" stop-color="#f1f1f1"/></linearGradient>
</defs>
<style>
 .panel{stroke:#444;stroke-width:0.7;stroke-dasharray:2.5 1.5}
 .lab{font-size:9px;font-weight:bold;fill:#111}
 .txt{font-size:9px;fill:#222}
 .dim{font-size:9px;fill:#555}
 .sm{font-size:8px;fill:#333}
 .mono{font-family:Courier,monospace;font-size:9px;font-weight:bold;fill:#222}
</style>''')
def T(x, y, s, cls="txt", extra=""): out.append(f'<text x="{x}" y="{y}" class="{cls}" {extra}>{s}</text>')
def line(x1, y1, x2, y2, c="#2b2b2b", w=0.7, m=None, dash=None):
    out.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{c}" stroke-width="{w}" fill="none"' + (f' marker-end="url(#{m})"' if m else '') + (f' stroke-dasharray="{dash}"' if dash else '') + '/>')
def rect(x, y, w, h, fill, stroke="#666", sw=0.35, rx=0, shadow=False):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"' + (' filter="url(#sh)"' if shadow else '') + '/>')

# palette (muted, as in Figures 1 and 3)
BLUE, LBLUE = "#1f4e9c", "#c9d9ef"          # tile work
DARK = "#2b2b2b"                            # task post
ORANGE, LORANGE = "#b5651d", "#f3cfa6"      # link occupancy (words x per-word time)
RED = "#b23b3b"                             # endpoint cost
GREEN, LGREEN = "#2a7f3f", "#cfe8d3"        # fused add
GREY = "#bdbdbd"                            # the other message on the link (contention)

# ---------------------------------------------------------------- layout
X0, X1 = 92, 496            # time axis from X0 to X1
YS, YL, YR = 36, 82, 114    # sender lane, link lane, receiver lane (top of the bar)
BH = 16                     # bar height
LH = 12                     # link band height
STEP = 270                  # x of the step boundary
POST = 5                    # width of a task post mark

out.append(f'<rect x="4" y="4" width="{W - 8}" height="{H - 8}" rx="5" fill="url(#gBg)" class="panel"/>')
# lane names
T(X0 - 6, YS + 11, "sender PE", "lab", 'text-anchor="end"')
T(X0 - 6, YL + 8, "link", "lab", 'text-anchor="end"')
T(X0 - 6, YR + 11, "receiver PE", "lab", 'text-anchor="end"')
# lane baselines
for y in (YS + BH, YR + BH): line(X0, y + 0.5, X1, y + 0.5, "#888", 0.5)
line(X0, YL + LH + 0.5, X1, YL + LH + 0.5, "#888", 0.5, dash="1.5 1.5")
# step boundary and step labels
line(STEP, 14, STEP, 144, "#444", 0.7, dash="3 2")
T((X0 + STEP) / 2, 23, "step 1", "dim", 'text-anchor="middle"')
T((STEP + X1) / 2, 23, "step 2", "dim", 'text-anchor="middle"')
# time axis
line(X0, 148, X1, 148, DARK, 0.8, "ak"); T(X1 - 2, 146, "time", "dim", 'text-anchor="end"')

def post(x, y, lane_h=BH): rect(x, y, POST, lane_h, DARK, DARK, 0)
def work(x, y, w, label=None):
    rect(x, y, w, BH, LBLUE, BLUE, 0.6, 2, shadow=True)
    if label: T(x + w / 2, y + 11.5, label, "sm", 'text-anchor="middle"')

# ---------------------------------------------------------------- sender: post, tile work, post of the send; step 2: idle then end
sx = X0 + 6
post(sx, YS); sx += POST
work(sx + 2, YS, 120, "tile work (kernel cost formula)"); sx += 2 + 120
post(sx + 2, YS); send_post_x = sx + 2; sx += 2 + POST
T(send_post_x + POST / 2, YS - 3, "post send", "sm", 'text-anchor="middle"')
# the sender finishes step 1 here; nothing in step 2 for this PE except a short tail
work(STEP + 20, YS, 80, "next tile")

# ---------------------------------------------------------------- link: endpoint, contention gap, occupancy band, endpoint
ep_w = 9                    # endpoint cost (width)
other_x0, other_w = send_post_x + POST, 36           # another message already holds the link (contention)
rect(other_x0, YL, other_w, LH, "url(#hatch2)", GREY, 0.5)
T(other_x0 + other_w / 2, YL + 8.5, "other", "sm", 'text-anchor="middle"')
# the message: endpoint at the source, waits for the link, occupies it for words x per-word time, endpoint at the dest
msg_x0 = other_x0 + other_w          # link free here
rect(msg_x0, YL, ep_w, LH, RED, RED, 0)                     # endpoint (send issue)
band_x0, band_w = msg_x0 + ep_w, 94
rect(band_x0, YL, band_w, LH, LORANGE, ORANGE, 0.6)
T(band_x0 + band_w / 2, YL + 8.5, "words × per-word time", "sm", 'text-anchor="middle"')
rect(band_x0 + band_w, YL, ep_w, LH, RED, RED, 0)         # endpoint (arrival, completion)
arr_x = band_x0 + band_w + ep_w
# contention gap bracket
line(send_post_x + POST, YL - 11, msg_x0, YL - 11, "#555", 0.6)
line(send_post_x + POST, YL - 13, send_post_x + POST, YL - 9, "#555", 0.6); line(msg_x0, YL - 13, msg_x0, YL - 9, "#555", 0.6)
T((send_post_x + POST + msg_x0) / 2, YL - 14, "contention", "sm", 'text-anchor="middle"')
# arrows: sender post -> link, link -> receiver
line(send_post_x + POST / 2, YS + BH + 1, send_post_x + POST / 2, YL - 1, ORANGE, 0.8, "ao")
line(arr_x, YL + LH + 1, arr_x, YR - 1, ORANGE, 0.8, "ao")

# ---------------------------------------------------------------- receiver: post, tile work, SEG wait up to the arrival, fused add, post; step 2
rx = X0 + 6
post(rx, YR); rx += POST
work(rx + 2, YR, 100, "tile work"); rx += 2 + 100
post(rx + 2, YR); rx += 2 + POST
# wait segment from the end of the receiver's own work to the arrival (hatched), SEG after the arrival
wait_x0 = rx + 1
rect(wait_x0, YR, arr_x - wait_x0, BH, "url(#hatch)", "#8a8a8a", 0.5)
T((wait_x0 + arr_x) / 2, YR + 11.5, "wait", "sm", 'text-anchor="middle"')
seg_w = 22
rect(arr_x, YR, seg_w, BH, "#dcdcdc", "#8a8a8a", 0.6)
T(arr_x + seg_w / 2, YR + 11.5, "SEG", "sm", 'text-anchor="middle" font-weight="bold"')
# fused add: rides on the receive, one post only
fa_x = arr_x + seg_w + 1
rect(fa_x, YR, 20, BH, LGREEN, GREEN, 0.6, 2, shadow=True); T(fa_x + 10, YR + 11.5, "+", "lab", 'text-anchor="middle"')
post(fa_x + 21, YR)
T(fa_x + 10, YR + BH + 10, "fused add", "sm", 'text-anchor="middle"')
# step 2 on the receiver: the next work starts after the fused add's post
nt_x = fa_x + 21 + POST + 4
work(nt_x, YR, X1 - 8 - nt_x, "next tile")

# ---------------------------------------------------------------- legend
LY = H - 8
out.append(f'<g transform="translate(10,{LY})">'
 f'<rect x="0" y="-7" width="9" height="7" fill="{LBLUE}" stroke="{BLUE}" stroke-width="0.6"/><text x="12" y="0" class="txt">tile work</text>'
 f'<rect x="58" y="-7" width="4" height="7" fill="{DARK}"/><text x="66" y="0" class="txt">task post</text>'
 f'<rect x="114" y="-7" width="9" height="7" fill="url(#hatch)" stroke="#8a8a8a" stroke-width="0.5"/><text x="126" y="0" class="txt">wait</text>'
 f'<rect x="152" y="-7" width="9" height="7" fill="#dcdcdc" stroke="#8a8a8a" stroke-width="0.6"/><text x="164" y="0" class="txt">SEG per wait</text>'
 f'<rect x="228" y="-7" width="9" height="7" fill="{LORANGE}" stroke="{ORANGE}" stroke-width="0.6"/><text x="240" y="0" class="txt">link words</text>'
 f'<rect x="294" y="-7" width="9" height="7" fill="{RED}"/><text x="306" y="0" class="txt">endpoint</text>'
 f'<rect x="352" y="-7" width="9" height="7" fill="url(#hatch2)" stroke="{GREY}" stroke-width="0.5"/><text x="364" y="0" class="txt">contention</text>'
 f'<rect x="420" y="-7" width="9" height="7" fill="{LGREEN}" stroke="{GREEN}" stroke-width="0.6"/><text x="432" y="0" class="txt">fused add</text>'
 '</g>')
out.append('</svg>')
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig', 'fig4_cost.svg'), 'w').write("\n".join(o for o in out if o != ''))
