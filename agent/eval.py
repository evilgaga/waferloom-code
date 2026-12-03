"""
agent/eval.py -- the ablation that decides whether "self-evolving" has content (2026-11-25).

Two passes over agent/eval/tasks.jsonl with the same backend/model/sizes:
    A  no experience, no reflection          (--no-exp --no-reflect)       every task cold
    B  experience ON: train tasks in order, accumulating the library; then the held-out tasks (transfer test)
Reports per task: success, iterations to first pass, best model cost, seed sensitivity (max-min over accepted
formulations), and the library growth.  "Evolution has content" iff B needs fewer iterations than A on the HELD-OUT
tasks (not only on train), with success rate not lower.

    python agent/eval.py --backend api --model claude-sonnet-4-5 --grid 8x8 --n 64 --b 8 [--repeats 1] [--out agent/runs/eval_<stamp>]
"""
import os, sys, json, argparse, shutil, datetime, csv
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import loop as L


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="api"); p.add_argument("--model", default=os.environ.get("WL_AGENT_MODEL", "claude-sonnet-4-5"))
    p.add_argument("--grid", default="8x8"); p.add_argument("--n", type=int, default=64); p.add_argument("--b", type=int, default=8); p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--max-iters", type=int, default=6); p.add_argument("--variants", type=int, default=1); p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--task-file", default=os.path.join(HERE, "eval", "tasks.jsonl")); p.add_argument("--seed-lib", default=os.path.join(HERE, "experience", "library.jsonl"))
    p.add_argument("--out", default=None); p.add_argument("--harness-timeout", type=int, default=900); p.add_argument("--llm-timeout", type=int, default=600)
    p.add_argument("--mock-dir", default=None); p.add_argument("--mock-reflect", action="store_true")
    a = p.parse_args()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S"); out = a.out or os.path.join(HERE, "runs", f"eval_{stamp}"); os.makedirs(out, exist_ok=True)
    tasks = [json.loads(l) for l in open(a.task_file) if l.strip()]
    train = [t for t in tasks if t.get("split") == "train"]; held = [t for t in tasks if t.get("split") == "heldout"]
    rows = []
    for rep in range(a.repeats):
        # pass A: cold
        A = argparse.Namespace(**vars(a), no_exp=True, no_reflect=True, exp=os.path.join(out, f"unused_{rep}.jsonl"), runs=os.path.join(out, f"A_{rep}"))
        for t in train + held:
            r = L.run_task(t, A); rows.append({"pass": "A_cold", "rep": rep, "split": t["split"], **_row(r)})
        # pass B: experience accumulates over train, then transfer to held-out
        lib = os.path.join(out, f"library_{rep}.jsonl"); shutil.copy(a.seed_lib, lib)
        B = argparse.Namespace(**vars(a), no_exp=False, no_reflect=False, exp=lib, runs=os.path.join(out, f"B_{rep}"))
        for t in train + held:
            r = L.run_task(t, B); n_lib = sum(1 for _ in open(lib)); rows.append({"pass": "B_exp", "rep": rep, "split": t["split"], "library_size": n_lib, **_row(r)})
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    # summary: per pass x split
    print(f"\n{'pass':8s} {'split':8s} {'tasks':>5s} {'success':>7s} {'mean_iters':>10s} {'mean_best_cost':>14s}")
    for ps in ("A_cold", "B_exp"):
        for sp in ("train", "heldout"):
            rs = [r for r in rows if r["pass"] == ps and r["split"] == sp]
            if not rs: continue
            ok = [r for r in rs if r["ok"]]
            mi = sum(r["iterations"] for r in rs) / len(rs); mc = (sum(r["best_cost"] for r in ok) / len(ok)) if ok else float("nan")
            print(f"{ps:8s} {sp:8s} {len(rs):5d} {len(ok)/len(rs):7.2f} {mi:10.2f} {mc:14.0f}")
    print(f"rows -> {out}/results.csv ; libraries -> {out}/library_<rep>.jsonl")


def _row(r):
    return {"task": r["task"], "ok": r["ok"], "iterations": r["iterations"], "best_cost": r.get("best_cost"), "seed_sensitivity": r.get("seed_sensitivity"),
            "exp_used": len(r.get("experience_used", [])), "exp_added": len(r.get("experience_added", [])), "run": r["run"]}


if __name__ == "__main__": main()
