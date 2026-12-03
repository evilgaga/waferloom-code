"""
agent/loop.py -- the self-evolving coding-agent loop around agent/harness.py (2026-11-25).

    task text  --(prompt + retrieved experience)-->  LLM writes plugin  -->  harness  --ok?-->  variant round  -->  reflect
                      ^                                                      |fail                                    |
                      +-------------------- repair prompt (stage, code, error, experience) <--+          experience library (jsonl)

    python agent/loop.py --task chol --backend api --model claude-sonnet-4-5 --grid 8x8 --n 64 --b 8
    python agent/loop.py --task-file agent/eval/tasks.jsonl --split train --backend claude-cli
    python agent/loop.py --task chol --backend mock --mock-dir agent/runs/mock_chol        (replays k.py files; no LLM)
    flags: --max-iters 6  --variants 1  --no-exp (ablation: no experience retrieved)  --no-reflect  --exp PATH
Every run writes agent/runs/<task>/<timestamp>/ with iter_k.py, iter_k.report.json, prompts sent, summary.json.
"""
import os, sys, re, json, time, argparse, subprocess, datetime
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
PROMPTS = os.path.join(HERE, "prompts")


# ------------------------------------------------------------------------------------------------ LLM backends
def call_llm(system, user, a, logdir, tag):
    open(os.path.join(logdir, f"{tag}.prompt.md"), "w").write("### SYSTEM\n" + system + "\n\n### USER\n" + user)
    if a.backend == "api":
        import anthropic
        client = anthropic.Anthropic()
        r = client.messages.create(model=a.model, max_tokens=16000, system=system, messages=[{"role": "user", "content": user}])
        text = "".join(blk.text for blk in r.content if getattr(blk, "type", "") == "text")
    elif a.backend == "claude-cli":
        cmd = ["claude", "-p", "--output-format", "text", "--model", a.model, "--system-prompt", system]
        r = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=a.llm_timeout)
        if r.returncode != 0: raise RuntimeError(f"claude -p failed: {r.stderr[-800:]}")
        text = r.stdout
    elif a.backend == "mock":
        k = len([f for f in os.listdir(logdir) if f.endswith(".response.md")])
        cands = sorted(f for f in os.listdir(a.mock_dir) if f.endswith(".py") or f.endswith(".json"))
        if k >= len(cands): raise RuntimeError(f"mock backend: no response #{k} in {a.mock_dir}")
        body = open(os.path.join(a.mock_dir, cands[k])).read()
        text = body if cands[k].endswith(".json") else "```python\n" + body + "\n```"
    else: raise ValueError(a.backend)
    open(os.path.join(logdir, f"{tag}.response.md"), "w").write(text)
    return text


def code_block(text):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text


def json_block(text):
    m = re.search(r"\[.*\]", text, re.S)
    try: return json.loads(m.group(0)) if m else []
    except Exception: return []


# ------------------------------------------------------------------------------------------------ experience library
def load_exp(path):
    if not os.path.exists(path): return []
    return [json.loads(l) for l in open(path) if l.strip()]


def save_exp(path, items):
    with open(path, "w") as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + "\n")


def retrieve(items, task_tags, stage=None, code=None, k=6):
    """score = tag overlap + trigger match on the harness code; fixes only when repairing, formulations when writing"""
    out = []
    for it in items:
        if it.get("status") == "retired": continue
        s = len(set(it.get("tags", [])) & set(task_tags))
        trig = (it.get("trigger") or "").lower()
        if code and (code.lower() in trig or (stage or "").lower().split("[")[0] in trig): s += 3
        if code is None and it.get("kind") in ("formulation", "text2eq", "reference"): s += 1
        if code is not None and it.get("kind") == "fix": s += 1
        if it.get("status") == "confirmed": s += 1
        if s > 0: out.append((s, it))
    out.sort(key=lambda x: -x[0])
    return [it for _, it in out[:k]]


def fmt_exp(items):
    if not items: return ""
    lines = ["# Experience from earlier tasks (each entry was verified by the harness; apply when relevant)"]
    for it in items:
        s = f"- [{it['id']} {it['kind']}] {it['lesson']}"
        if it.get("before"): s += f"\n    before: {it['before']}"
        if it.get("after"): s += f"\n    after:  {it['after']}"
        lines.append(s)
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ harness
def run_harness(plugin, a, out):
    cmd = [sys.executable, os.path.join(HERE, "harness.py"), plugin, "--grid", a.grid, "--n", str(a.n), "--b", str(a.b), "--out", out, "--place", "both", "--tol", str(a.tol)]
    r = None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.harness_timeout, cwd=ROOT)
        rep = json.load(open(os.path.join(out, "report.json")))
    except subprocess.TimeoutExpired:
        rep = {"ok": False, "stage": "harness", "code": "timeout", "error": f"harness exceeded {a.harness_timeout}s"}
    except Exception as e:
        tail = (r.stdout[-1500:] + "\n" + r.stderr[-1500:]) if r is not None else ""
        rep = {"ok": False, "stage": "harness", "code": "crash", "error": f"{e!r}\n{tail}"}
    return rep


def summary_of(rep):
    if not rep.get("ok"): return f"FAIL {rep.get('stage')} [{rep.get('code')}]"
    ds = "; ".join(f"{d['place']}: steps {d['steps']}, multicasts {d['multicasts']}, dest-words {d['dest_words']}, model {d['cost']['dag_calib2']} (lean {d['cost']['dag_lean']})" for d in rep["designs"])
    ks = "; ".join(f"{k}: vector {v['vector']} scalar {v['scalar']} ({v['model_cycles']} cyc)" for k, v in rep["stages"]["vectorise"].items())
    return f"best placement {rep['best']['place']} model {rep['best']['dag_calib2']} cycles | {ds} | kernels: {ks}"


# ------------------------------------------------------------------------------------------------ one task
def run_task(task, a):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    rd = os.path.join(a.runs, task["id"], stamp); os.makedirs(rd, exist_ok=True)
    system = open(os.path.join(PROMPTS, "system.md")).read() + "\n\n" + open(os.path.join(PROMPTS, "api.md")).read()
    example = open(os.path.join(HERE, "kernels", "chol.py")).read() if task["id"] != "chol" else open(os.path.join(HERE, "kernels", "_template.py")).read()
    exp = [] if a.no_exp else load_exp(a.exp)
    tags = task.get("tags", []) + [task["id"]]
    used_ids = set(); traj = []; attempts = []
    nb = a.n // a.b
    # ---- write
    got = retrieve(exp, tags) if exp else []
    user = open(os.path.join(PROMPTS, "task.md")).read().format(task_text=task["text"], n=a.n, nb=nb, b=a.b, grid=a.grid, task_id=task["id"], example=example, experience=fmt_exp(got))
    code = code_block(call_llm(system, user, a, rd, "iter_0")); used_ids |= {g["id"] for g in got}
    plugin = os.path.join(rd, "iter_0.py"); open(plugin, "w").write(code)
    rep = run_harness(plugin, a, os.path.join(rd, "h_0")); attempts.append({"iter": 0, "kind": "write", "ok": rep.get("ok"), "stage": rep.get("stage"), "code": rep.get("code"), "exp": [g["id"] for g in got]})
    traj.append(f"## attempt 0 (write)\nverdict: {summary_of(rep)}\n" + (f"error:\n{rep.get('error')}\n" if not rep.get("ok") else ""))
    # ---- repair loop
    it = 0; prev_fail = None
    while not rep.get("ok") and it < a.max_iters:
        it += 1
        got = retrieve(exp, tags, rep.get("stage"), rep.get("code")) if exp else []
        user = open(os.path.join(PROMPTS, "repair.md")).read().format(stage=rep.get("stage"), code=rep.get("code"), error=(rep.get("error") or "")[:4000], experience=fmt_exp(got), previous=code)
        new = code_block(call_llm(system, user, a, rd, f"iter_{it}"))
        prev_fail = (rep.get("stage"), rep.get("code"), [g["id"] for g in got]); code = new
        plugin = os.path.join(rd, f"iter_{it}.py"); open(plugin, "w").write(code)
        rep = run_harness(plugin, a, os.path.join(rd, f"h_{it}"))
        passed_prev = rep.get("ok") or (rep.get("stage") != prev_fail[0])
        attempts.append({"iter": it, "kind": "repair", "ok": rep.get("ok"), "stage": rep.get("stage"), "code": rep.get("code"), "exp": prev_fail[2], "passed_previous_stage": passed_prev})
        for e in exp:                                           # credit: the retrieved entries whose stage was then passed
            if e["id"] in prev_fail[2]:
                e["uses"] = e.get("uses", 0) + 1
                if passed_prev: e["helped"] = e.get("helped", 0) + 1
                if passed_prev and e.get("source_task") != task["id"] and e.get("status") == "candidate": e["status"] = "confirmed"
        used_ids |= set(prev_fail[2])
        traj.append(f"## attempt {it} (repair of {prev_fail[0]} [{prev_fail[1]}])\nverdict: {summary_of(rep)}\n" + (f"error:\n{rep.get('error')}\n" if not rep.get("ok") else "") + f"diff vs previous:\n{diff(attempts, rd, it)}\n")
    result = {"task": task["id"], "run": rd, "ok": bool(rep.get("ok")), "iterations": it + 1, "attempts": attempts, "experience_used": sorted(used_ids), "formulations": []}
    if rep.get("ok"):
        result["formulations"].append({"iter": it, "best": rep["best"], "designs": [(d["place"], d["cost"]["dag_calib2"], d["steps"], d["multicasts"]) for d in rep["designs"]]})
        final = plugin
        # ---- variant round: a second formulation, compared under the same mapping search
        for v in range(a.variants):
            user = open(os.path.join(PROMPTS, "variant.md")).read().format(summary=summary_of(rep), previous=code)
            vcode = code_block(call_llm(system, user, a, rd, f"variant_{v}"))
            vp = os.path.join(rd, f"variant_{v}.py"); open(vp, "w").write(vcode)
            vrep = run_harness(vp, a, os.path.join(rd, f"hv_{v}")); vi = 0
            while not vrep.get("ok") and vi < 2:                   # a variant gets two repairs
                vi += 1
                user = open(os.path.join(PROMPTS, "repair.md")).read().format(stage=vrep.get("stage"), code=vrep.get("code"), error=(vrep.get("error") or "")[:4000], experience=fmt_exp(retrieve(exp, tags, vrep.get("stage"), vrep.get("code")) if exp else []), previous=vcode)
                vcode = code_block(call_llm(system, user, a, rd, f"variant_{v}_repair_{vi}")); open(vp, "w").write(vcode)
                vrep = run_harness(vp, a, os.path.join(rd, f"hv_{v}_{vi}"))
            traj.append(f"## variant {v}\nverdict: {summary_of(vrep)}\n" + (f"error:\n{vrep.get('error')}\n" if not vrep.get("ok") else ""))
            if vrep.get("ok"):
                result["formulations"].append({"variant": v, "best": vrep["best"], "designs": [(d["place"], d["cost"]["dag_calib2"], d["steps"], d["multicasts"]) for d in vrep["designs"]]})
                if vrep["best"]["dag_calib2"] < rep["best"]["dag_calib2"]: final = vp
        result["final_plugin"] = final; result["best_cost"] = min(f["best"]["dag_calib2"] for f in result["formulations"])
        result["seed_sensitivity"] = (max(f["best"]["dag_calib2"] for f in result["formulations"]) - result["best_cost"]) if len(result["formulations"]) > 1 else None
    # ---- reflect -> experience candidates
    if not a.no_reflect and (a.backend != "mock" or a.mock_reflect):
        user = open(os.path.join(PROMPTS, "reflect.md")).read().format(trajectory="\n".join(traj)[:30000])
        items = json_block(call_llm(system, user, a, rd, "reflect"))
        allexp = load_exp(a.exp); nid = max([int(e["id"][1:]) for e in allexp if e["id"][1:].isdigit()] + [0])
        added = []
        for itx in items:
            if not isinstance(itx, dict) or "lesson" not in itx: continue
            nid += 1
            e = {"id": f"e{nid}", "kind": itx.get("kind", "fix"), "tags": [t.lower() for t in itx.get("tags", [])] + tags, "trigger": itx.get("trigger", ""), "lesson": itx["lesson"],
                 "before": itx.get("before", ""), "after": itx.get("after", ""), "evidence": {"task": task["id"], "run": rd, "note": itx.get("evidence", "")},
                 "status": "candidate", "source_task": task["id"], "uses": 0, "helped": 0, "created": stamp}
            allexp.append(e); added.append(e["id"])
        # merge the use/help counters updated above
        cnt = {e["id"]: e for e in exp}
        for e in allexp:
            if e["id"] in cnt: e["uses"], e["helped"], e["status"] = cnt[e["id"]].get("uses", 0), cnt[e["id"]].get("helped", 0), cnt[e["id"]].get("status", e.get("status"))
        save_exp(a.exp, allexp); result["experience_added"] = added
    elif exp:
        save_exp(a.exp, exp)
    json.dump(result, open(os.path.join(rd, "summary.json"), "w"), indent=1)
    print(f"[{task['id']}] {'OK' if result['ok'] else 'FAIL'} iterations {result['iterations']} best {result.get('best_cost')} seed-sensitivity {result.get('seed_sensitivity')} exp used {len(used_ids)} added {len(result.get('experience_added', []))}  -> {rd}")
    return result


def diff(attempts, rd, it):
    import difflib
    a = open(os.path.join(rd, f"iter_{it-1}.py")).read().splitlines(); b = open(os.path.join(rd, f"iter_{it}.py")).read().splitlines()
    return "\n".join(list(difflib.unified_diff(a, b, lineterm="", n=1))[:120])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task"); p.add_argument("--task-file", default=os.path.join(HERE, "eval", "tasks.jsonl")); p.add_argument("--split", default=None, help="train|heldout|all (with --task-file and no --task)")
    p.add_argument("--backend", default="api", choices=["api", "claude-cli", "mock"]); p.add_argument("--model", default=os.environ.get("WL_AGENT_MODEL", "claude-sonnet-4-5"))
    p.add_argument("--mock-dir"); p.add_argument("--mock-reflect", action="store_true")
    p.add_argument("--grid", default="8x8"); p.add_argument("--n", type=int, default=64); p.add_argument("--b", type=int, default=8); p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--max-iters", type=int, default=6); p.add_argument("--variants", type=int, default=1)
    p.add_argument("--exp", default=os.path.join(HERE, "experience", "library.jsonl")); p.add_argument("--no-exp", action="store_true"); p.add_argument("--no-reflect", action="store_true")
    p.add_argument("--runs", default=os.path.join(HERE, "runs")); p.add_argument("--harness-timeout", type=int, default=900); p.add_argument("--llm-timeout", type=int, default=600)
    a = p.parse_args()
    tasks = [json.loads(l) for l in open(a.task_file) if l.strip()]
    if a.task: tasks = [t for t in tasks if t["id"] == a.task] or [{"id": a.task, "text": a.task, "tags": []}]
    elif a.split and a.split != "all": tasks = [t for t in tasks if t.get("split") == a.split]
    results = [run_task(t, a) for t in tasks]
    if len(results) > 1:
        print("\ntask        ok  iters  best_cost  seed_sens  exp_used")
        for r in results: print(f"{r['task']:10s}  {str(r['ok']):5s} {r['iterations']:4d}  {str(r.get('best_cost')):>9s}  {str(r.get('seed_sensitivity')):>9s}  {len(r['experience_used'])}")


if __name__ == "__main__": main()
