import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys, os, json
sys.path.insert(0, _HERE); sys.path.insert(0, _ROOT)
import fabric as F, fabsim
from ir_point import IRPoint
from expand3d import expand_3d_local
from expand import Expanded

for layout in ("interleaved", "blocked"):
    pt = IRPoint("3d", 8, 8, {"c_r": 2, "c_c": 2, "layout": layout, "m": 64, "k": 64, "n": 64, "inlayer": "local"})
    ex = expand_3d_local(pt)
    f = F.Fabric(8, 8)
    res = f.allocate([ph.streams for ph in ex.phases if ph.streams])
    color_of = {}
    for c in f.colors:
        for names in c.names:
            for nm in names: color_of[nm] = c.cid
    # which switch position each color is in during each phase
    print(f"[{layout}] phases: {[ph.name for ph in ex.phases]}  colors={res['colors']} positions={res['positions']} sub_phases={res['sub_phases']}")
    # simulate each communicating phase with the fabric at that phase's positions
    for pi, ph in enumerate([p for p in ex.phases if p.streams]):
        pos = {}
        for c in f.colors:
            for p_idx, phs in enumerate(c.phases):
                if pi in phs:
                    for pe in c.positions[p_idx]:
                        pos.setdefault(pe, {})[c.cid] = p_idx
        tbl = fabsim.route_table(f, pos)
        nsub = max(len(v) for v in ph.steps.values())
        problems = []
        for s in range(nsub):
            expected, got = {}, {}
            for pe, steps in ph.steps.items():
                if s >= len(steps): continue
                for stream, direction, words, buf in steps[s].sends:
                    try:
                        dl = fabsim.inject(tbl, 8, 8, pe, color_of[stream], fabsim.DIR[direction], (stream, pe, buf))
                    except RuntimeError as e:
                        problems.append(f"sub-step {s}: {e}"); continue
                    for d, pl in dl.items(): got.setdefault(d, []).extend(pl)
                for stream, words, buf in steps[s].recvs:
                    expected.setdefault(pe, []).append((stream, buf))
            for pe in set(expected) | set(got):
                e = sorted(expected.get(pe, [])); g = sorted((p[0], p[2]) for p in got.get(pe, []))
                if e != g: problems.append(f"sub-step {s}: PE {pe} expected {e} got {g}")
        print(f"   phase {ph.name}: {nsub} sub-steps, {len(ph.streams)} stream classes -> {'OK' if not problems else problems[:3]}")
    out = f"{_HERE}/out_3d_c4_{layout}"
    os.makedirs(out, exist_ok=True)
    json.dump({f"{pe[0]},{pe[1]}": {"layer": ex.layer_of[pe],
               "phases": [{"name": ph.name, "steps": [{"compute": st.compute, "sends": st.sends, "recvs": st.recvs} for st in ph.steps.get(pe, [])]} for ph in ex.phases]}
               for pe in ex.layer_of}, open(os.path.join(out, "pe_programs.json"), "w"), indent=1)
    # routing with switch positions
    routes = {}
    for c in f.colors:
        for p_idx, tbl in enumerate(c.positions):
            for pe, (rx, tx) in tbl.items():
                routes.setdefault(f"{pe[0]},{pe[1]}", {}).setdefault(f"c{c.cid}", {})[f"pos{p_idx}"] = {"rx": sorted(rx), "tx": sorted(tx), "phases": sorted(c.phases[p_idx])}
    json.dump(routes, open(os.path.join(out, "routes.json"), "w"), indent=1)
    print(f"   emitted {out}: pe_programs.json, routes.json (switch positions per color per phase)")
