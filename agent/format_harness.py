"""
Judge for a driver-format submission (agent/prompts/format_api.md).

    python agent/format_harness.py agent/formats/sell.py --out /tmp/h_sell [--grid 4x4 --n 128]

Stages, first failure stops: load -> roundtrip -> kernels -> csl -> package -> cost.  report.json in --out.
"""
import sys, os, json, importlib.util, subprocess, traceback, time
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.normpath(os.path.join(_HERE, ".."))
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, "compiler"))
import numpy as np


def load(path):
    import kernelgen as KG
    spec = importlib.util.spec_from_file_location("fmt_plugin", path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    cands = [v for v in vars(mod).values() if isinstance(v, type) and issubclass(v, KG.DriverFormat) and v is not KG.DriverFormat]
    assert len(cands) == 1, f"expected one DriverFormat subclass, found {len(cands)}"
    F = cands[0](); assert F.name.isalnum() and F.name.islower(), "name must be lowercase alphanumeric"
    assert F.name not in ("csr", "coo", "ell", "dia"), "name clashes with a built-in format"
    KG.register_format(F)
    return F


def test_tiles(rng):
    import sparse as SP
    out = {"random 10%": SP.sparse_matrix(64, "elem:0.1", seed=0)[:16, :24],
           "power-law rows": SP.sparse_matrix(128, "plaw:6", seed=1)[:24, :32],
           "banded": SP.sparse_matrix(64, "eband:2", seed=2)[:16, :16],
           "empty rows": np.zeros((12, 20), np.float32), "all zero": np.zeros((8, 8), np.float32)}
    out["empty rows"][[1, 5, 9], [3, 7, 11]] = [1.5, -2.0, 0.5]
    return out


def roundtrip(F, tiles):
    for nm, t in tiles.items():
        packed = np.asarray(F.pack(t), np.float32); s = np.concatenate([np.zeros(5, np.float32), packed, np.zeros(3, np.float32)])
        rec = np.zeros_like(t); ks = []
        for r, c, v, k in F.py_iter(s, 5):
            assert 0 <= r < t.shape[0] and 0 <= c < t.shape[1], f"{nm}: (r,c)=({r},{c}) outside the tile"
            rec[r, c] += v; ks.append(int(k))
        assert np.allclose(rec, t, atol=1e-6), f"{nm}: pack -> py_iter does not reproduce the tile (max diff {np.abs(rec - t).max():.2e})"
        assert sorted(ks) == list(range(len(ks))), f"{nm}: k must be a permutation of 0..stored-1 (got {len(ks)} entries, {len(set(ks))} distinct)"
    return {nm: int(np.asarray(F.pack(t)).size) for nm, t in tiles.items()}


def kernels(F, rng):
    import kernelgen as KG, sparse as SP
    A = SP.sparse_matrix(64, "elem:0.1", seed=0)[:16, :24]; x = rng.standard_normal(24).astype(np.float32); X = rng.standard_normal((24, 8)).astype(np.float32)
    Sm = (SP.sparse_matrix(64, "elem:0.1", seed=1)[:16, :24] != 0).astype(np.float32); Ad = rng.standard_normal((16, 8)).astype(np.float32); Bd = rng.standard_normal((24, 8)).astype(np.float32)
    B2 = SP.sparse_matrix(64, "elem:0.1", seed=2)[:24, :12]
    f = F.name
    tests = [("spmv", KG.Spec("y[i] += A[i,j] * x[j]", (f, "dense")), [F.pack(A), x], 16, 1, A @ x),
             ("spmm N=8", KG.Spec("C[i,k] += A[i,j] * B[j,k]", (f, "dense")), [F.pack(A), X.ravel()], 16 * 8, 8, A @ X),
             ("sddmm K=8 (mask)", KG.Spec("C[i,j] += A[i,k] * B[j,k] * S[i,j]", ("dense", "dense", f), "pattern"), [Ad.ravel(), Bd.ravel(), F.pack(Sm)], None, 8, None),
             ("spgemm A=fmt B=csr", KG.Spec("C[i,k] += A[i,j] * B[j,k]", (f, "csr")), [F.pack(A), SP.pack_tile(B2, "csr")], 16 * 12, 12, A @ B2)]
    res = {}
    for nm, sp, ins, out_words, N, ref in tests:
        if ref is None:          # sddmm: the pattern output is in the plugin's own nonzero order: rebuild it through py_iter
            s0 = np.asarray(F.pack(Sm), np.float32); order = list(F.py_iter(s0, 0)); out_words = len(order)
            dense = (Ad @ Bd.T) * Sm; ref = np.array([dense[r, c] * (1.0 if v else 0.0) for r, c, v, k in sorted(order, key=lambda t: t[3])], np.float32)
        store = np.zeros(out_words + sum(len(t) for t in ins), np.float32); offs = []; p = out_words
        for t in ins: store[p:p + len(t)] = np.asarray(t, np.float32); offs.append(p); p += len(t)
        sp.run(store, 0, offs, N)
        err = float(np.abs(store[:out_words] - np.asarray(ref, np.float32).ravel()).max())
        res[nm] = err
        assert err <= 1e-4, f"{nm}: generated kernel on the packed store vs reference max err {err:.2e}"
    return res


def csl_text(F):
    import kernelgen as KG, csl_lint
    sp = KG.Spec("C[i,k] += A[i,j] * B[j,k]", (F.name, "dense")); text = sp.csl()
    bad = [ln for ln in text.splitlines() if "fn " in ln and not ln.startswith("fn ")]
    assert not bad, "a plugin may not define nested functions"
    for ln in text.splitlines():
        for builtin in csl_lint.CSL_BUILTIN_TYPES:
            assert not __import__("re").search(rf"\b(const|var)\s+{builtin}\s*:", ln), f"shadows builtin type {builtin}: {ln.strip()}"
    return len(text.splitlines())


def package(F, out, grid, n):
    import kernelgen as KG
    KG.register_format(F)
    plugin_path = os.path.abspath(sys.argv[1])
    cmd = [sys.executable, os.path.join(_ROOT, "tensor_stmt.py"), "gen", "--what", "spmv", "--grid", grid, "--n", str(n), "--pattern", "plaw:8", "--format", F.name, "--plugin", plugin_path, "--out", out]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=_ROOT)
    m = __import__("re").search(r"executor max abs err ([0-9.e+-]+)", r.stdout)
    assert m, "package build failed:\n" + r.stdout[-2000:] + r.stderr[-2000:]
    err = float(m.group(1)); assert err <= 1e-4, f"package executor err {err:.2e}"
    lint = subprocess.run([sys.executable, os.path.join(_ROOT, "compiler", "csl_lint.py"), out], capture_output=True, text=True, cwd=_ROOT)
    assert lint.stdout.strip().endswith("OK"), "lint:\n" + lint.stdout[-1500:]
    return {"executor_err": err, "lint": "OK", "dir": out}


def cost(F):
    import sparse as SP, kernelgen as KG
    KG.register_format(F)
    rows = {}
    for pat in ("elem:0.05", "plaw:12", "eband:3"):
        A = SP.sparse_matrix(256, pat, seed=0); tiles = [A[i*32:(i+1)*32, j*32:(j+1)*32] for i in range(8) for j in range(8)]
        rows[pat] = {f: round(sum(SP.tile_cycles(SP.tile_stats(t), f, 1) for t in tiles)) for f in SP.all_formats()}
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("plugin"); ap.add_argument("--out", required=True); ap.add_argument("--grid", default="4x4"); ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0)
    report = {"plugin": a.plugin, "stages": {}, "ok": False}; t0 = time.time()
    stages = [("load", lambda: load(a.plugin))]
    F = None
    for name, fn in stages + [("roundtrip", lambda: roundtrip(F, test_tiles(rng))), ("kernels", lambda: kernels(F, rng)), ("csl", lambda: csl_text(F)),
                              ("package", lambda: package(F, os.path.join(a.out, "spmv_pkg"), a.grid, a.n)), ("cost", lambda: cost(F))]:
        try:
            res = fn()
            if name == "load": F = res; res = F.name
            report["stages"][name] = {"ok": True, "result": res}; print(f"  [ok] {name}: {res if not isinstance(res, dict) else json.dumps(res)[:200]}")
        except Exception as e:
            report["stages"][name] = {"ok": False, "error": str(e), "trace": traceback.format_exc()[-1500:]}
            report["stage"] = name; print(f"  [FAIL] {name}: {e}"); break
    else:
        report["ok"] = True
    report["seconds"] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print("PASS" if report["ok"] else f"FAIL at {report.get('stage')}", f"({report['seconds']} s)")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
