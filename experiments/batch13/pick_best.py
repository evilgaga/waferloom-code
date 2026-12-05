#!/usr/bin/env python3
"""batch13: the measured winner of every top-K shortlist and the model's rank of it.

  python3 pick_best.py RESULTS.csv [RESULTS2.csv ...]

RESULTS.csv: one row per run with a package column (e.g. chol_8x8_64/r2_b8_mirror_band_c1_unrolled, or the bare
directory name) and a cycle column (cycles_max / max_pe_cycles / cycles); repeated runs of a package -> median.
Prints, per configuration: the candidates in the model's order with measured cycles, the measured winner, the model's
rank of it, whether the model's first choice was the measured best, and its loss (model pick / measured best - 1).
Writes picked.json beside this script (the table of results takes the winner's cycles from there).
"""
import sys, os, csv, json, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
CYC = ("cycles_max", "max_pe_cycles", "cycles", "max_cycles")

def load(paths):
    meas = {}
    for p in paths:
        for row in csv.DictReader(open(p)):
            pk = row.get("package") or row.get("name") or ""
            col = next((c for c in CYC if row.get(c) not in (None, "")), None)
            if not pk or col is None: continue
            try: meas.setdefault(pk.strip().strip("/"), []).append(float(row[col]))
            except ValueError: pass
    return {k: statistics.median(v) for k, v in meas.items()}

def main():
    meas = load(sys.argv[1:]); out = {}; hits = 0; n = 0
    for cfg in sorted(os.listdir(os.path.join(HERE, "hw"))):
        tk = os.path.join(HERE, "hw", cfg, "topk.json")
        if not os.path.exists(tk): continue
        cands = json.load(open(tk))["candidates"]
        rows = []
        for c in cands:
            pk = c["package"]; m = meas.get(f"{cfg}/{pk}", meas.get(pk))
            pred = c.get("silicon", c.get("predicted", c.get("calib2")))
            rows.append((c["rank"], pk, pred, m))
        got = [r for r in rows if r[3] is not None]
        if not got: print(f"{cfg}: no measurement yet"); continue
        best = min(got, key=lambda r: r[3]); first = next((r for r in rows if r[0] == 1), None)
        n += 1; hits += (best[0] == 1)
        loss = (first[3] / best[3] - 1) if first and first[3] is not None else None
        print(f"{cfg}: measured best {best[1]} {best[3]:.0f} cycles = model rank {best[0]}" + (f"; model's pick costs {100 * loss:+.1f}%" if loss is not None else ""))
        for r in rows: print(f"    rank {r[0]}  {r[1]:44s} model {r[2]}  measured {r[3] if r[3] is not None else '-'}")
        out[cfg] = {"best": best[1], "cycles": best[3], "model_rank_of_best": best[0], "model_pick_loss": loss,
                    "candidates": [{"rank": r[0], "package": r[1], "model": r[2], "measured": r[3]} for r in rows]}
    if n: print(f"\nmodel's first choice was the measured best in {hits} of {n} configurations")
    json.dump(out, open(os.path.join(HERE, "picked.json"), "w"), indent=1)

if __name__ == "__main__": main()
