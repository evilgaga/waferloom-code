import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""validate a 3D-local IR point: allocate chains as atomic bundles, then simulate each EFFECTIVE
phase (after auto-splitting) with the switch positions of that phase; chains deferred to a later
sub-phase run there."""
import sys; sys.path.insert(0, _HERE); sys.path.insert(0, _ROOT)
import fabric as F, fabsim
from ir_point import IRPoint
from expand3d import expand_3d_local

def validate(h, w, c_r, c_c, layout, m=256, k=256, n=256, verbose=True):
    pt = IRPoint("3d", h, w, {"c_r": c_r, "c_c": c_c, "layout": layout, "m": m, "k": k, "n": n, "inlayer": "local"})
    ex = expand_3d_local(pt)
    comm_phases = [p for p in ex.phases if p.streams]
    f = F.Fabric(h, w); res = f.allocate([ph.bundles for ph in comm_phases])
    assert res["ok"], res
    color_of = {nm: c.cid for c in f.colors for names in c.names for nm in names}
    phase_of = res["phase_of"]
    eff_phases = sorted(set(phase_of.values()))
    ok_all = True
    for ep in eff_phases:
        pos = {}
        for c in f.colors:
            for p_idx, phs in enumerate(c.phases):
                if ep in phs:
                    for pe in c.positions[p_idx]: pos.setdefault(pe, {})[c.cid] = p_idx
        tbl = fabsim.route_table(f, pos)
        # the programs whose streams belong to this effective phase
        problems = []; nsub = 0
        for ph in comm_phases:
            nsub_ph = max(len(v) for v in ph.steps.values())
            for s in range(nsub_ph):
                expected, got = {}, {}
                for pe, steps in ph.steps.items():
                    if s >= len(steps): continue
                    for stream, direction, words, buf in steps[s].sends:
                        if phase_of[stream] != ep: continue
                        try: dl = fabsim.inject(tbl, h, w, pe, color_of[stream], fabsim.DIR[direction], (stream, pe, buf))
                        except RuntimeError as e: problems.append(str(e)); continue
                        for d, pl in dl.items(): got.setdefault(d, []).extend(pl)
                    for stream, words, buf in steps[s].recvs:
                        if phase_of[stream] != ep: continue
                        expected.setdefault(pe, []).append((stream, buf))
                for pe in set(expected) | set(got):
                    if sorted(expected.get(pe, [])) != sorted((p[0], p[2]) for p in got.get(pe, [])): problems.append(f"PE {pe} mismatch sub-step {s}")
                if expected or got: nsub += 1
        ok_all &= not problems
        if verbose:
            print(f"  {h}x{w} c={c_r}x{c_c} {layout:11s} effective phase {ep}: {nsub} sub-steps -> {'OK' if not problems else problems[:2]}")
    if verbose:
        print(f"      colors={res['colors']} positions={res['positions']} sub_phases={res['sub_phases']}")
    return ok_all, res

if __name__ == "__main__":
    for cfg in ((8, 8, 2, 2, "interleaved"), (8, 8, 2, 2, "blocked"), (16, 16, 4, 4, "interleaved"), (16, 16, 4, 4, "blocked"), (32, 32, 2, 8, "blocked"), (32, 32, 4, 4, "blocked")):
        validate(*cfg)
