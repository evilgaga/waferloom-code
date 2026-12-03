"""check_role.py -- execute a role-program package's pe_role.py (the python print of pe.csl's state machine) on
all PEs with an asynchronous fabric driver, compare with expected_store.json, and detect DMA races.

DMA timing layer (2026-11-27, after the role_gemm tearing on CS-3): a posted receive starts writing its landing
region as soon as the message exists in the fabric, and the program may only rely on it after the WAIT whose mask
covers the receive's queue bit (exactly the CSL's wmask_cur / pre_cur); a posted send keeps reading its source
regions until the WAIT that covers its out bit.  Every program access reported by pe_role.py (HOOK) is checked:
    read  of a region with an unretired receive landing in it            -> RACE (torn read: the gemm symptom)
    write to a region with an unretired receive, or read by a live send  -> RACE
    landing of a receive over a live send's source or another landing    -> RACE
    a second receive posted on a queue bit that is still in flight       -> RACE (queue rebound in flight)
    a wait on a bit nothing was posted on                                -> HANG (the CSL would never complete)
Events from each PE: post_recv (l, s, color, off, words, bit), send (l, s, color, data), prewait (l, s, mask),
wait (l, s, mask; -1 = everything outstanding, the BARRIER diagnostic), done.
    python compiler/check_role.py DIR [DIR...]      exit 1 on a numeric mismatch OR any race"""
import os as _os, sys, json, importlib.util
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, tilegen


def overlaps(a, b): return a[0] < b[0] + b[1] and b[0] < a[0] + a[1]


def check(d: str, verbose=True):
    spec = importlib.util.spec_from_file_location("pe_role", f"{d}/pe_role.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    init = json.load(open(f"{d}/initial_store.json")); desc = json.load(open(f"{d}/desc_store.json")); expect = json.load(open(f"{d}/expected_store.json"))
    W, BB = m.W, m.BB; b = int(round(BB ** 0.5))
    kernels = {nm: tilegen.instance(nm, [(b, b)] * (2 if nm in ("chol", "add") else 1 if nm == "lu" else 3)) for nm in m.KERNELS}
    stores, gens, pending = {}, {}, {}
    fabric = {}                                   # (l, s, color, line) -> data
    recvs = {}                                    # pe -> list of dicts (in-flight receives)
    sends = {}                                    # pe -> list of (bit, regions)
    races = []; cur_pe = [None]
    def line_of(pe, color): return pe[0] if color < W else pe[1]
    def race(msg):
        races.append(msg)
        if verbose and len(races) <= 12: print("  RACE " + msg)
    # ---- the hook: every program access of the current PE's store
    def hook(kind, *a):
        pe = cur_pe[0]
        if kind == "read":
            off, words = a
            for r in recvs[pe]:
                if overlaps((off, words), (r["off"], r["words"])):
                    race(f"PE {pe} level {r['l']} sub {r['s']}: program READS [{off},{off + words}) while receive on colour {r['color']} (bit {r['bit']}) into [{r['off']},{r['off'] + r['words']}) is in flight ({'landed' if r['landed'] else 'not yet landed'})")
        elif kind == "write":
            off, words = a
            for r in recvs[pe]:
                if overlaps((off, words), (r["off"], r["words"])):
                    race(f"PE {pe} level {r['l']} sub {r['s']}: program WRITES [{off},{off + words}) while a receive lands there")
            for bit, regions in sends[pe]:
                if any(overlaps((off, words), rg) for rg in regions):
                    race(f"PE {pe}: program WRITES [{off},{off + words}) while a send (bit {bit}) still reads it")
        elif kind == "send_src":
            regions, bit = a
            if any(b_ == bit for b_, _ in sends[pe]):
                race(f"PE {pe}: second send posted on out bit {bit} before the first was waited")
            sends[pe].append((bit, regions))
    m.HOOK = hook
    def land(pe, r):
        key = (r["l"], r["s"], r["color"], line_of(pe, r["color"]))
        if r["landed"] or key not in fabric: return
        data = fabric[key]
        if len(data) != r["words"]:
            race(f"level {r['l']} sub {r['s']}: PE {pe} posted {r['words']} words on colour {r['color']} but the message has {len(data)}")
        for bit, regions in sends[pe]:
            if any(overlaps((r["off"], r["words"]), rg) for rg in regions):
                race(f"PE {pe} level {r['l']} sub {r['s']}: receive lands in [{r['off']},{r['off'] + r['words']}) while a send (bit {bit}) still reads it")
        for r2 in recvs[pe]:
            if r2 is not r and overlaps((r["off"], r["words"]), (r2["off"], r2["words"])) and not (r["off"] >= m.SCRATCH and r2["off"] >= m.SCRATCH):
                race(f"PE {pe} level {r['l']} sub {r['s']}: two in-flight receives overlap at [{r['off']},{r['off'] + r['words']})")
        stores[pe][r["off"]:r["off"] + min(r["words"], len(data))] = data[:r["words"]]; r["landed"] = True
    def land_all():
        for pe in recvs:
            for r in recvs[pe]: land(pe, r)
    def retire(pe, mask, where):
        for r in list(recvs[pe]):
            if mask == -1 or (r["bit"] & mask):
                key = (r["l"], r["s"], r["color"], line_of(pe, r["color"]))
                if key not in fabric:
                    race(f"{where}: PE {pe} waits on colour {r['color']} line {key[3]} (level {r['l']} sub {r['s']}) but nothing was sent -> HANG")
                land(pe, r); recvs[pe].remove(r)
        sends[pe] = [(bit, rg) for bit, rg in sends[pe] if not (mask == -1 or (bit & mask))]
    def advance(pe):
        """run the PE until its next wait/done, recording posts and sends"""
        cur_pe[0] = pe
        while True:
            ev = pending[pe]
            if ev[0] == "post_recv":
                _, l, s, color, off, words, bit = ev
                if any(r["bit"] == bit for r in recvs[pe]):
                    race(f"PE {pe} level {l} sub {s}: receive posted on queue bit {bit} while the previous receive on that queue is still in flight")
                r = {"l": l, "s": s, "color": color, "off": off, "words": words, "bit": bit, "landed": False}
                recvs[pe].append(r); land(pe, r)
            elif ev[0] == "send":
                key = (ev[1], ev[2], ev[3], line_of(pe, ev[3]))
                assert key not in fabric, f"level {ev[1]} sub {ev[2]}: two floods on colour {ev[3]} line {key[3]}"
                fabric[key] = ev[4]; land_all()
            elif ev[0] == "prewait":
                retire(pe, ev[3], f"pre-wait level {ev[1]} sub {ev[2]}")
            else: return
            pending[pe] = next(gens[pe])
    for key in init:
        y, x = map(int, key.split(",")); pe = (y, x)
        stores[pe] = np.array(init[key], np.float32); recvs[pe] = []; sends[pe] = []
        gens[pe] = m.run_pe(x, y, stores[pe], [int(v) for v in desc[key]], None, kernels); cur_pe[0] = pe; pending[pe] = next(gens[pe]); advance(pe)
    while any(ev[0] != "done" for ev in pending.values()):
        waiting = [(ev[1], ev[2]) for ev in pending.values() if ev[0] == "wait"]
        if not waiting: break
        cur = min(waiting)
        for pe in pending:
            if pending[pe][0] == "wait" and (pending[pe][1], pending[pe][2]) == cur:
                retire(pe, pending[pe][3], f"wait level {cur[0]} sub {cur[1]}")
                cur_pe[0] = pe; pending[pe] = next(gens[pe]); advance(pe)
    left_r = [(pe, r) for pe in recvs for r in recvs[pe]]; left_s = [(pe, x) for pe in sends for x in sends[pe]]
    if left_s: race(f"{len(left_s)} sends never waited at program end (their source may be overwritten / the program may exit mid-send)")
    if left_r:
        kept_left = [(pe, r) for pe, r in left_r if r["off"] < m.SCRATCH]
        if kept_left: race(f"{len(kept_left)} KEPT receives never waited at program end")
        print(f"  note: {len(left_r)} receives never waited at program end (lazy drains at the last level; their landing region is the scratch run) -- not a race unless the host reads it")
    err = 0.0; n = 0
    for key, blocks in expect.items():
        y, x = map(int, key.split(","))
        for name, (off, vals) in blocks.items():
            got = stores[(y, x)][off:off + len(vals)]; want = np.array(vals, np.float32)
            err = max(err, float(np.abs(got - want).max()) if (got.shape == want.shape and np.all(np.isfinite(got))) else float("inf")); n += 1   # NaN / short store = failure
    print(f"{d}: python print of pe.csl on all PEs vs expected_store ({n} blocks): max abs err {err:.2e}; DMA races {len(races)}")
    return err, races


if __name__ == "__main__":
    bad = 0
    for d in sys.argv[1:]:
        err, races = check(d); bad += (err > 1e-3) or bool(races)
    sys.exit(1 if bad else 0)
