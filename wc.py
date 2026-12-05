#!/usr/bin/env python3
"""
wc.py -- one entry point for the wafer compiler (2026-11-24).

  python wc.py search gemm    --grid 256x256 --mkn 4096,4096,4096 --dtype f16      rank algorithm x mapping members
  python wc.py search gemv    --grid 8x8 --n 64                                     reduction-tree search (exhaustive at P=8)
  python wc.py search stencil --pes 64 --field 256x256 [--diag]                     PE-grid shape under the steady-state cost
  python wc.py gen spmv      --grid 8x8 --n 512 --pattern elem:0.05 --N 1|8 --tree chain|binary --format csr|coo|ell|dia|auto --xp 1|2|4 --reorder none|rcm|nnzsnake --split uniform|nnz [--design extract.json:extracted:nnzsnake] --arch hw --out DIR   sparse-tile SpMV / SpMM package
  python tensor_stmt.py gen --what spmv|spmm|sddmm|spgemm --grid 8x8 --n 512 --pattern plaw:12 --out DIR   package from a statement with GENERATED tile kernels (kernelgen)
  python tensor_stmt.py                                                             index-statement front end (docs/sparse_unified_design.md step A): regression vs the hand-written DAG constructors
  python spmv_extract.py      --grid 8x8 --n 512 --pattern plaw:12                      extraction from the identity closure (DP + calib2 re-rank) vs the enumerated search
  python wc.py search spmv    --grid 8x8 --n 512 --pattern elem:0.05                       format (csr/coo/ell/dia/auto per tile) x tree x N under the tile cost model
  python wc.py search sparse  --alg chol|lu|gemm --n 128 --pattern band:2|random:0.25 --blocks 8,16 --place cyclic,mirror_band   block-sparse pruning vs dense (sparse.py)
  python wc.py gen gemv      --grid 8x8 --n 64 --tree searched|searched_stream|searched_v2|searched_v2_stream|chain|twolevel2|binary|kary3|bine|unbalanced25|twophase4bine|double_<any of these> --dtype f32 --arch sim|hw --out DIR
  python wc.py gen stencil   --grid 8x8 --field 64x64 --T 10 [--diag] [--tiles: tilegen kernel, halos streamed] [--mapping column --Z 64: one z-column per PE] --dtype f32 --arch sim|hw --out DIR
  python wc.py gen transpose --grid 8x8 --b 8 --dtype f32 --arch sim|hw --out DIR
  python wc.py gen chol      --grid 8x8 --n 64 --b 8 --layout cyclic|blocked --arch sim|hw --out DIR     (hand-written schedule)
  python wc.py gen dag       --alg chol|trsm|gemm|lu --grid 8x8 --n 64 --b 8 --place cyclic|blocked --arch sim|hw --out DIR
                             (GENERIC: block equations -> scheduler -> package, one straight-line program per PE class)
  python wc.py gen role      --alg chol|trsm|gemm|lu --grid 8x8 --n 64 --b 8 --place cyclic|blocked --arch sim|hw --out DIR
                             (ROLE PROGRAM: same equations as a symbolic loop program -> ONE pe.csl for every PE with
                             runtime role branches + per-level descriptors; code size independent of n; emit_role.py)
  gen chol / gen dag take --mode relay|multicast|segments|ring (how multicasts are lowered; default segments since 2026-11-25)
  gen ... --materialised / --task-protocol: batch-1 v2 forms of the tile kernels / segment protocol (A/B against the hand-written forms)
  gen ... --tiles --dsd-switch: tilegen's fallback form (no @set_dsd_length)
  every gen takes --no-stream (landed receives instead of the streaming RECVADD/ADDFWD forms) and
  every gen takes --barrier: emit the old WAIT-all protocol instead of per-op waits + lookahead posting (overlap), for A/B
  python wc.py search place  --alg chol|trsm|gemm|lu --grid 8x8 --n 64 --b 8                 placements under the DAG cost, vs the hand-written schedule
  python wc.py check DIR [DIR ...]                                                  selfcheck + csl_lint of generated packages
  python wc.py ir  trsm|gemm|reduce|identities|spmv                                      run the algorithm-layer (egglog) checks

What every `gen` does, automatically:  algorithm/mapping object -> DFSchedule.verify -> fabric lowering (routes,
colors, queues) -> instruction tables -> lean CSL (one file per PE class) + layout.csl + host run.py + initial /
expected stores -> numpy execution of the SAME tables against a reference.  The package in DIR is then built and
run by hand on a machine with the Cerebras SDK (sim) or on CS-3 (hw):  cd DIR && bash build.sh
run.py prints  "max abs error over expected blocks"  and  "cycles: max/min | model".
"""
import argparse, os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "compiler"))


def grid(s): h, w = s.lower().split("x"); return int(h), int(w)
def arch_of(a): return "wse3-hw" if a == "hw" else "wse3-sim-1.4"


def cmd_search(a):
    import numpy as np
    if a.what == "gemm":
        import schedule_v4 as S4, gemm_mapping as GM, math
        h, w = grid(a.grid); m, k, n = map(int, a.mkn.split(","))
        hw = S4.HW(alpha=1, link=1, gamma=0.5, mem=a.mem, tile_gamma=True, step_overhead=700, dtype=a.dtype)
        rows = GM.search(m, k, n, h, w, hw); feas = [r for r in rows if r["cost"] < math.inf]
        print(f"{len(rows)} (member x mapping) points, {len(feas)} feasible; best 10:")
        for r in feas[:10]:
            print(f"  c={r['c']} layers {r.get('c_r','-')}x{r.get('c_c','-')} {r.get('inlayer','-'):5s} {r.get('layout','-'):11s} cost {r['cost']/1e3:8.0f}k colors {r['colors']:2d} mem {r['mem']:6.0f} tree {r['tree']}")
    elif a.what == "gemv":
        import gemv_tree_search as G
        h, w = grid(a.grid); c = G.calibrate()
        name, t, v, rows = G.search(h, a.n, c, exhaustive=(h <= 8), hop_pt=a.hop_pt)
        for k_ in sorted(rows, key=rows.get)[:8]: print(f"  {k_:18s} {rows[k_]:8.0f}")
        print(f"  BEST {name}: {v:.0f} cycles  {t.bracketing()}  {t.stats()}")
        # record the pick where `gen gemv --tree searched` reads it (2026-12-03: the search only printed it)
        import json; fp = f"{HERE}/experiments/gemv_tree_search.json"; db = json.load(open(fp))
        import reduce_tree_search as RS
        db["results"][f"{h}x{h}_n{a.n}_hoppt{a.hop_pt}"] = {"best": name, "predicted": v, "stats": t.stats(), "bracketing": t.bracketing() if h <= 16 else None,
                                                             "families": rows, "tree": G._tree_json(t), "model": "cost_dag.predict (one model)",
                                                             "top": [{"predicted": c, "tree": G._tree_json(tt)} for c, tt in RS.TOP]}
        json.dump(db, open(fp, "w"), indent=1)
    elif a.what == "place":
        import dataflow as DF, blockdag as BD, cost_dag as CD
        DF.LITE = False; nb = a.n // a.b; h, w = grid(a.grid)
        g = {"chol": lambda: BD.cholesky_dag(nb, a.b), "trsm": lambda: BD.trsm_dag(nb, nb, a.b), "gemm": lambda: BD.gemm_dag(nb, nb, nb, a.b), "lu": lambda: BD.lu_dag(nb, a.b)}[a.alg]()
        hand = {"chol": lambda: DF.chol_2d(h, w, a.n, a.b), "trsm": lambda: DF.trsm_2d(h, w, a.n, a.n, a.b)}.get(a.alg)
        rows = []
        if hand: rows.append(("hand-written " + a.alg, hand()))
        for pname in DF.PLACEMENTS:
            if pname == "blocked" and (nb % h or nb % w): continue
            place = DF.placement(pname, h, w, nb)
            rows.append((f"generic {pname}", BD.schedule(g, h, w, place, a.b)))
        print(f"{a.alg} n={a.n} b={a.b} on {h}x{w}: DAG model, lean constants (HOP=10 LINK_W=1 TASK=30, HOP_PT=5) and relay-interpreter constants (300/20/200)")
        for name, S in rows:
            nc, words = BD.comm_volume(S)
            print(f"  {name:22s} steps {len(S.steps):3d} multicasts {nc:4d} dest-words {words:6d}  lean {CD.simulate(S, 10, 1, 30, relay=False, HOP_PT=5, contention=True):8.0f}  relay-interp {CD.simulate(S, 300, 20, 200):8.0f}")
    elif a.what == "spmv":
        import sparse as SP; h, w = grid(a.grid)
        A = SP.sparse_matrix(a.n, a.pattern, seed=0)
        f = SP.matrix_features(A)
        print(f"spmv/spmm n={a.n} {a.grid} pattern {a.pattern}: nnz {f['nnz']}, avg row {f['average']:.1f}, CV {f['CV']:.2f}, diagonals for 90% of nnz {f['diags_for_90pct']}, dia_pad {f['dia_pad']:.1f}; calib2 with the per-format tile cost (sparse.py constants, uncalibrated); err = numpy vs A @ X")
        for N in (1, 8):
            for r in SP.spmv_search(h, w, A, N, trees=tuple(a.trees.split(",")), xps=tuple(int(x) for x in a.xp.split(",")), reorders=tuple(a.reorder.split(",")), splits=tuple(a.split.split(","))):
                mix = "/".join(f"{k}{v}" for k, v in r["mix"].items() if v)
                print(f"  N={N} {r['reorder']:8s} {r['split']:7s} {r['format']:5s} {r['tree']:6s} xp={r['xp']} bal {r['nnz_balance']:.2f} tiles {mix:22s} words {r['tile_words_total']:6d} worst-tile {r['worst_tile_cycles']:6d} steps {r['steps']:3d} calib2 {r['calib2']:7d} err {r['err']:.1e}")
    elif a.what == "sparse":
        # block-sparse layer (sparse.py): the same block DAG pruned by a structural pattern, costed against the dense DAG on the same matrix
        import sparse as SP; h, w = grid(a.grid)
        rows = SP.search(a.alg, a.n, [int(x) for x in (a.blocks or str(a.b)).split(",")], h, w, a.pattern, a.place.split(","))
        print(f"{a.alg} n={a.n} {a.grid} pattern {a.pattern}: calib2, err = pruned vs dense schedule on the same matrix")
        for r in rows: print(f"  b={r['b']:3d} {r['place']:11s} pruned={str(r['pruned']):5s} ops {r['ops']:5d} (dropped {r['dropped']:5d}) steps {r['steps']:4d} mcast {r['multicasts']:5d} PEs {r['pes_used']:3d} balance {r['balance']:.2f} calib2 {r['calib2']:8d}" + (f" err {r['err']:.1e}" if r['err'] is not None else ""))
    elif a.what == "block":
        # block size b is a MAPPING-LAYER variable: same equations, different granularity; costed with the tile
        # kernels' own (tilegen) cost per op and the DAG model, under both carrier constant sets
        import dataflow as DF, blockdag as BD, cost_dag as CD, tilegen as TG
        DF.LITE = False; h, w = grid(a.grid)
        tiles = {"chol": ["chol", "trsmrt", "gemm", "syrk"], "trsm": ["trsm", "gemm_sub"], "gemm": ["gemm_add"], "lu": ["lu", "trsm_lu", "trsm_ru", "gemm_sub"]}[a.alg]
        print(f"{a.alg} n={a.n} on {h}x{w}: block size sweep (tilegen kernel costs; DAG model lean 10/1/30 and relay-interp 300/20/200)")
        for b in (4, 8, 16, 32):
            if a.n % b: continue
            nb = a.n // b
            g = {"chol": lambda: BD.cholesky_dag(nb, b), "trsm": lambda: BD.trsm_dag(nb, nb, b), "gemm": lambda: BD.gemm_dag(nb, nb, nb, b), "lu": lambda: BD.lu_dag(nb, b)}[a.alg]()
            place = DF.placement(a.place, h, w, nb)
            S = BD.schedule(g, h, w, place, b); BD.tiles_for(S, tiles, b)
            for nm, K in S.tiles.items():                       # per-op cycles -> per-flop rate for the DAG model
                fl = next((o.flops for o in g.ops if o.name == nm), None)
                if fl: CD.RATES[nm] = TG.cost(K)["cycles"] / fl
            mem = max(sum(S.words_of(bk) for bk in S.initial if S.home(bk) == pe) for pe in {S.home(bk) for bk in S.initial})
            nc, words = BD.comm_volume(S)
            print(f"  b={b:3d} nb={nb:3d}  steps {len(S.steps):4d} multicasts {nc:5d} dest-words {words:7d} mem/PE {mem:6d}  lean {CD.simulate(S, 10, 1, 30, relay=False, HOP_PT=5, contention=True):9.0f}  relay-interp {CD.simulate(S, 300, 20, 200):9.0f}")
    elif a.what == "stencil":
        import stencil_search as SS, dataflow as DF, cost_dag as CD, localgen
        Ny, Nx = grid(a.field); P = a.pes
        for h in (d for d in range(1, P + 1) if P % d == 0):
            w = P // h
            if Ny % h or Nx % w or Ny // h < 3 or Nx // w < 3: continue
            S = DF.stencil_2d(h, w, Ny, Nx, 4, diag=a.diag); bx, by = S.stencil
            CD.RATES["stencil9" if a.diag else "stencil"] = (localgen.cost_stencil9(bx, by) / (9 * bx * by)) if a.diag else (localgen.cost_stencil(bx, by) / (5 * bx * by))
            CD.RATES["halo"] = CD.RATES["halo_ew"] = CD.RATES["halo_ns"] = localgen.cost_halo(bx, by) / (2 * (bx + by))
            c = DF.steady_cost(S, lambda X: CD.simulate(X, HOP=10, LINK_W=1, TASK=30, relay=False, HOP_PT=5, contention=True))
            print(f"  grid {h:3d}x{w:<3d} tile {bx:3d}x{by:<3d}  cycles/iter {c:8.0f}")


def cmd_gen(a):
    h, w = grid(a.grid); arch = arch_of(a.arch)
    if getattr(a, "barrier", False):
        import emit_interp, stream_fuse; emit_interp.OVERLAP = False; emit_interp.HOIST = False; stream_fuse.ENABLED = False
    if getattr(a, "no_stream", False):
        import stream_fuse; stream_fuse.ENABLED = False
    if getattr(a, "dsd_switch", False):
        import tilegen; tilegen.DSD_LENGTH_MODE = "switch"
    if getattr(a, "inline_dsd", False):
        import tilegen; tilegen.MATERIALISE_OPERANDS = False; tilegen.EMIT_FORM = "materialised"
    if getattr(a, "materialised", False):
        import tilegen; tilegen.EMIT_FORM = "materialised"
    # segment protocol D (direct dispatch from the completion task) by kernel type -- batch 2 CS-3 (2026-11-27):
    # chol neutral (-0.1..+0.25%), GEMV -12% (bine 447 -> 392 with D off), stencil -4.8% (13,113 -> 12,478): D is off
    # by default for gemv and stencil, on for the block-DAG kernels; --task-protocol forces it off, --direct-protocol on
    want_task = getattr(a, "task_protocol", False) or (a.what in ("gemv", "stencil") and not getattr(a, "direct_protocol", False))
    if want_task:
        import emit_df_unrolled; emit_df_unrolled.PROTOCOL = "task"
    if getattr(a, "role_v1", False):
        import emit_role; emit_role.PROTOCOL = "v1"
    if getattr(a, "role_barrier", False):
        import emit_role; emit_role.BARRIER = True
    if getattr(a, "role_profile", False):
        import emit_role; emit_role.PROFILE = True
    if getattr(a, "stagger_axes", False):
        import parametric; parametric.STAGGER_AXES = True
    if a.what == "gemv":
        import gen_gemv_tree as G, reduce_tree as RT
        trees = {"chain": RT.chain(0, h - 1, h // 2), "twolevel2": RT.twolevel(h, 2), "binary": RT.binary(0, h - 1, "left"), "kary3": RT.kary(0, h - 1, 3),
                 # SC26 poster families (Pasqualoni/Canini/De Sensi): Bine on a line, unbalanced binary, two-phase bine
                 "bine": RT.bine_line(0, h - 1), "unbalanced25": RT.unbalanced(0, h - 1, 0.25, "mid"), "twophase4bine": RT.twophase(h, 4, "bine", "bine")}
        # R13 split trees (2026-12-01): double_<name> = the tree and its mirror on the two halves of the vector (MeshGEMV's shape)
        trees.update({"double_" + k: RT.double(v) for k, v in list(trees.items())})
        if a.tree.startswith("top:"):             # the k-th best tree of the last `search gemv` (top-K shortlist)
            import json; res = json.load(open(f"{HERE}/experiments/gemv_tree_search.json"))["results"]
            t = G.from_json(res[f"{h}x{h}_n{a.n}_hoppt5.0"]["top"][int(a.tree[4:]) - 1]["tree"])
        elif a.tree.startswith("family:"):          # a named family of the tree search (top-K shortlist, 2026-12-03)
            import reduce_tree_search as RS
            fam = RS.named_families(h, a.n // h); fam.update(RS.split_families(dict(fam), 2)); t = fam[a.tree[len("family:"):]]
        elif a.tree in ("searched", "searched_stream", "searched_v2", "searched_v2_stream"):
            import json; res = json.load(open(f"{HERE}/experiments/gemv_tree_search.json"))["results"]
            if a.tree.startswith("searched_v2"):           # calibration_v2 (refit on the batch-1 CS-3 points, SEG term)
                key = f"{h}x{h}_n{a.n}_calib2_{'streamed' if a.tree.endswith('stream') else 'landed'}"
            else:
                suffix = "_streamed" if a.tree == "searched_stream" else ""
                key = next(k for k in res if k.startswith(f"{h}x{h}_n{a.n}_hoppt") and k.endswith(suffix) and (suffix or not k.endswith("_streamed")))
            t = G.from_json(res[key]["tree"])
        else: t = trees[a.tree]
        G.build(h, a.n, t, a.dtype, arch, a.out)
    elif a.what == "stencil":
        import gen_stencil as GS
        if a.mapping == "column":
            # one grid point per PE in x, y and a z-column of --Z words on the PE (csl-examples 25-pt / wse-stencil mapping)
            GS.build_stencil_col(h, w, a.Z, a.T, a.dtype, arch, a.out)
        else:
            Ny, Nx = grid(a.field); GS.build_stencil(h, w, Ny, Nx, a.T, a.dtype, arch, a.out, diag=a.diag, tiles=a.tiles)
    elif a.what == "spmv":
        # CSR-tile SpMV / SpMM (sparse.py): y = A x (--N 1) or Y = A X (--N cols); x segments cast down columns, partials reduced along rows by --tree
        import sparse as SP
        A = SP.sparse_matrix(a.n, a.pattern, seed=0)
        if getattr(a, "design", None):
            # explicit design from spmv_extract.py --save: "<file>:<extracted|enumerated>:<reorder>"
            import json; f, kind, ro = a.design.split(":"); d = json.load(open(f))[kind][ro]
            SP.build_spmv_design(h, w, A, a.N, d, arch, a.out, mode=a.mode, fmt=a.format, dtype=a.dtype)
        else:
            SP.build_spmv(h, w, A, a.N, a.tree if a.tree in ("chain", "binary") else "chain", arch, a.out, mode=a.mode, fmt=a.format, xp=int(a.xp), reorder_kind=a.reorder, split=a.split, dtype=a.dtype)
    elif a.what == "transpose":
        import gen_stencil as GS
        GS.build_transpose(h, a.b, a.dtype, arch, a.out)
    elif a.what == "chol":
        import gen_lean, dataflow as DF
        S = DF.chol_2d(h, w, a.n, a.b, layout=a.layout)
        gen_lean.build(S, a.out, arch, "chol", a.n, dtype=a.dtype, layout=a.layout, mode=a.mode)
    elif a.what == "dag":
        import gen_lean, dataflow as DF, blockdag as BD, check_package as CP
        DF.LITE = False; nb = a.n // a.b
        g = {"chol": lambda: BD.cholesky_dag(nb, a.b), "trsm": lambda: BD.trsm_dag(nb, nb, a.b), "gemm": lambda: BD.gemm_dag(nb, nb, nb, a.b), "lu": lambda: BD.lu_dag(nb, a.b)}[a.alg]()
        place = DF.placement(a.place, h, w, nb)
        extra = None; title = f"{a.alg} generic {a.place} n={a.n} b={a.b}"
        if a.layers > 1:
            # 2.5D layering + reduction tree (layering.py): rewrite the DAG, shift the partials' homes, stores from the
            # unlayered schedule's numpy result (so the hardware is checked against the SAME answer as the 2D package)
            import layering as LY, make_initial_store as MIS, numpy as np
            tree = LY.tree_family(a.layer_tree, a.layers); dh, dw = (int(x) for x in a.layer_shift.split(","))
            S0 = BD.schedule(g, h, w, place, a.b); BD.tiles_for(S0, LY.KERNELS[a.alg], a.b)
            mats = LY._mats(a.alg, a.n, a.b, np.random.default_rng(0)); ref = MIS.run_numpy(S0, mats)
            g = LY.layer_reduce(g, a.layers, tree, a.layer_mode, b=a.b); place = LY.shifted_home(place, h, w, dh, dw)
            want = lambda blk: ref.get(blk) if not blk[0].startswith("P") else None
            extra = lambda out, tables, stores, info: MIS.write_stores(S, mats, want, out, a.b, a.alg)
            title = f"{a.alg} 2.5D c={a.layers} {a.layer_mode} shift({dh},{dw}) tree {tree.bracketing()} {a.place} n={a.n} b={a.b}"
        S = BD.schedule(g, h, w, place, a.b, name=title)
        if a.alg == "lu": BD.tiles_for(S, ["lu", "trsm_lu", "trsm_ru"], a.b)      # tilegen kernels (vectorised from scalar IR)
        elif a.tiles: BD.tiles_for(S, {"chol": ["chol", "trsmrt", "gemm", "syrk"], "trsm": ["trsm", "gemm_sub"], "gemm": ["gemm_add"]}[a.alg], a.b)
        gen_lean.build(S, a.out, arch, a.alg, a.n, dtype=a.dtype, mode=a.mode, extra=extra)
        if a.trace and a.layers == 1:
            import make_initial_store as MIS, numpy as np, layering as LY
            mats = LY._mats(a.alg, a.n, a.b, np.random.default_rng(0)); CP.check(a.out, h, w, trace=(S, mats))
        elif a.trace: CP.check(a.out, h, w, trace=(S, mats))
        else: CP.check(a.out, h, w)
    elif a.what == "role":
        import emit_role, check_role
        em = emit_role.build(a.alg, a.n // a.b, h, w, a.place, a.b, a.out, a.arch, layers=a.layers, tree=a.layer_tree, shift=tuple(int(x) for x in a.layer_shift.split(",")))
        err, races = check_role.check(a.out)
        print(f"role program: pe.csl {len(em.pe_csl(a.arch).splitlines())} lines for every PE, desc <= {em.desc_words} i16 words/PE, store {em.store_words} f32 words/PE; python print of pe.csl vs expected: {err:.1e}; DMA races {len(races)}")
    # resource budgets at packaging time (batch4, 2026-12-01): L9 DSRs per function, L10 per-PE memory, L12 operators
    import csl_lint
    _lp = csl_lint.lint_dir(a.out); _lw = csl_lint.WARNINGS.get(a.out, [])
    for x in _lp[:3]: print("  LINT:", x)
    for x in _lw[:2]: print("  lint warning:", x)
    if _lp: print(f"  LINT: {len(_lp)} problems; this package is expected to FAIL on CS-3 (see compiler/csl_lint.py). Not shipping it is the right call.")
    print(f"package written to {a.out}; build and run it with:  cd {a.out} && bash build.sh")


def cmd_auto(a):
    """search over (c, tree, layer mode, shift, b) with the DAG cost model, then emit the chosen design as the
    unrolled package (and the role program when possible); writes DIR/auto.json with the ranked candidates"""
    import subprocess, json, layering as LY
    h, w = map(int, a.grid.split("x")); blocks = [int(x) for x in a.blocks.split(",")] if a.blocks else [a.b]
    rows = []
    for b in blocks:
        if a.n % b or a.n // b < max(h, w): continue
        rs = LY.search(a.alg, a.n // b, b, h, w, tuple(int(x) for x in a.layers.split(",")), tuple(a.trees.split(",")), tuple(a.modes.split(",")), place_kind=a.place, check=not a.no_check)
        for r in rs: r["b"] = b
        rows += rs
    # memory feasibility first (2026-12-01): candidates whose unrolled program would not fit a PE (blockdag.resource_estimate,
    # the lint's 44 KB) rank after every one that fits; if none fits the role carrier is the only emission
    rows.sort(key=lambda r: (not r.get("fits", True), r[LY.RANK])); best = rows[0]
    if not best.get("fits", True): print(f"auto: no candidate fits a PE as an unrolled program (best needs {best['mem_kb']} KB > 44 KB); only the role carrier is emitted")
    print(f"auto: {len(rows)} candidates; best: b={best['b']} place={best['place']} c={best['c']} {best['mode']} shift {best['shift']} tree {best['tree']} -> {LY.RANK} {best[LY.RANK]} (calib2 {best['calib2']}; 2D b={a.b}: {LY.RANK} {next((r[LY.RANK] for r in rows if r['c'] == 1 and r['b'] == a.b), None)})")
    os.makedirs(a.out, exist_ok=True); json.dump({"best": best, "top": rows[:20], "args": vars(a)}, open(f"{a.out}/auto.json", "w"), indent=1, default=str)

    def emit(c, out, carrier):
        common = ["--alg", a.alg, "--grid", a.grid, "--n", str(a.n), "--b", str(c["b"]), "--arch", a.arch, "--place", c["place"], "--dtype", a.dtype]
        if carrier == "unrolled":
            lay = ["--layers", str(c["c"]), "--layer-tree", c.get("family", "binary"), "--layer-mode", c["mode"], "--layer-shift", c["shift"].strip("()")] if c["c"] > 1 else []
            cmd = [sys.executable, f"{HERE}/wc.py", "gen", "dag"] + common + ["--tiles"] + lay + ["--out", out]
        else:
            rl = ["--layers", str(c["c"]), "--layer-tree", c.get("family", "binary"), "--layer-shift", c["shift"].strip("()")] if c["c"] > 1 else []
            if a.alg == "gemm": rl += ["--stagger-axes"]      # the role GEMM tears on CS-3 without the two-axis stagger (batch4 G2)
            cmd = [sys.executable, f"{HERE}/wc.py", "gen", "role"] + common + rl + ["--out", out]
        print("  " + " ".join(cmd[2:])); subprocess.run(cmd, check=True)
    role_ok = lambda c: (c["c"] == 1 or a.alg == "chol") and c["place"] in ("cyclic", "blocked")

    if getattr(a, "top", 1) > 1:
        # TOP-K (2026-12-03): the model shortlists, the silicon decides.  K candidates that differ in block size,
        # placement, layer count or carrier (the unrolled program where it fits a PE, else the role program), each
        # emitted as its own package; topk.json keeps the model's rank and prediction for the model-vs-silicon check
        seen, picks = set(), []
        for r_ in rows:
            carrier = "unrolled" if r_.get("fits", True) else "role"
            if carrier == "role" and not role_ok(r_): continue
            # only an IDENTICAL design is a duplicate (the three layer-tree families collapse to one tree at c=2, so
            # the search lists that design three times); designs that differ in any parameter are all candidates
            key = (r_["b"], r_["place"], r_["c"], r_.get("mode"), str(r_.get("shift")), str(r_.get("tree")), carrier)
            if key in seen: continue
            seen.add(key); picks.append((r_, carrier))
            if len(picks) == a.top: break
        man = []
        for k, (c, carrier) in enumerate(picks, 1):
            name = f"r{k}_b{c['b']}_{c['place']}_c{c['c']}_{carrier}" + (f"_{c.get('mode')}_s{str(c.get('shift')).strip('()').replace(',', '')}" if c["c"] > 1 else "")
            emit(c, f"{a.out}/{name}", carrier)
            man.append({"rank": k, "package": name, "b": c["b"], "place": c["place"], "c": c["c"], "carrier": carrier,
                        "tree": c.get("tree"), "mode": c.get("mode"), "shift": c.get("shift"), LY.RANK: c[LY.RANK], "mem_kb": c.get("mem_kb")})
        json.dump({"rank_by": LY.RANK, "candidates": man, "args": vars(a)}, open(f"{a.out}/topk.json", "w"), indent=1, default=str)
        print(f"auto: top {len(man)} packages in {a.out}: " + ", ".join(f"{m['package']} ({m[LY.RANK]})" for m in man))
        return
    if best.get("fits", True): emit(best, f"{a.out}/unrolled", "unrolled")
    if a.role and role_ok(best): emit(best, f"{a.out}/role", "role")
    print(f"auto: packages in {a.out}/unrolled" + (f" and {a.out}/role" if a.role else ""))


def cmd_check(a):
    import subprocess
    subprocess.run([sys.executable, f"{HERE}/compiler/selfcheck.py"] + a.dirs); subprocess.run([sys.executable, f"{HERE}/compiler/csl_lint.py"] + a.dirs)


def cmd_ir(a):
    import subprocess
    if a.what == "dump":
        # the mapping IR (IR2) of a schedule as a file: JSON (the object) and .txt (one line per step)
        import json, dataflow as DF, blockdag as BD
        DF.LITE = False; h, w = grid(a.grid)
        if a.alg in ("chol", "trsm", "gemm", "lu"):
            g = {"chol": BD.cholesky_dag, "trsm": BD.trsm_dag, "gemm": BD.gemm_dag, "lu": BD.lu_dag}[a.alg]
            nb = a.n // a.b; g = g(nb, nb, nb, a.b) if a.alg == "gemm" else g(nb, a.b)
            place = DF.placement(a.place, h, w, nb)
            S = BD.schedule(g, h, w, place, b=a.b, name=a.alg)
        elif a.alg == "chol_2d": S = DF.chol_2d(h, w, a.n, a.b)
        elif a.alg == "chol_25d": S = DF.chol_25d(h, w, a.n, a.b, 2, 2)
        elif a.alg == "chol_rank1": S = DF.chol_rank1(h, a.n)
        elif a.alg == "stencil": S = DF.stencil_2d(h, w, a.n, a.n, a.T)
        else: raise SystemExit(f"unknown --alg {a.alg}")
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(DF.to_dict(S), open(a.out + ".json", "w"), indent=1)
        open(a.out + ".txt", "w").write(DF.to_text(S) + "\n")
        svg = DF.to_svg(S, labels=len(S.steps) <= 12)
        open(a.out + ".html", "w").write("<!doctype html><meta charset='utf-8'><style>body{font-family:system-ui;background:#fff;color:#1d1f24} :root{--code:#f0eee7;--panel:#fff;--line:#d9d6cc;--ir1:#2f6f4e;--ir2:#0f5f8a;--muted:#5d6270} .m{font-family:ui-monospace,Menlo,monospace;font-size:11px} .mu{fill:#5d6270} svg{max-width:100%;height:auto}</style>" + svg)
        print(f"IR2 written: {a.out}.json ({len(S.steps)} steps), {a.out}.txt, {a.out}.html (space-time diagram)"); return
    f = {"trsm": "ir1/trsm_egraph.py", "gemm": "gemm_egraph.py", "reduce": "reduce_egraph.py", "identities": "identities_egraph.py", "spmv": "spmv_egraph.py"}[a.what]
    subprocess.run([sys.executable, f"{HERE}/{f}"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search"); s.add_argument("what", choices=["gemm", "gemv", "stencil", "place", "block", "sparse", "spmv"]); s.add_argument("--place", default="cyclic"); s.add_argument("--alg", default="chol"); s.add_argument("--b", type=int, default=8); s.add_argument("--grid", default="8x8"); s.add_argument("--mkn", default="4096,4096,4096"); s.add_argument("--xp", default="1,2,4", help="spmv: x pipelining segments to search (official 'train' = segmented cast of x)"); s.add_argument("--reorder", default="none,rcm,nnzsnake", help="spmv: row/col permutation before tiling (none | rcm | nnzsnake)"); s.add_argument("--split", default="uniform,nnz", help="spmv: block boundaries (uniform | nnz = equal-nnz cut)"); s.add_argument("--trees", default="chain,binary", help="spmv: reduction trees (chain | binary | search = the shared reduce_tree_search over every bracketing of the PE columns)")
    s.add_argument("--dtype", default="f16"); s.add_argument("--mem", type=int, default=24000); s.add_argument("--n", type=int, default=64); s.add_argument("--hop-pt", type=float, default=5.0)
    s.add_argument("--pes", type=int, default=64); s.add_argument("--field", default="256x256"); s.add_argument("--diag", action="store_true"); s.add_argument("--pattern", default="band:2", help="sparse: band:<bw> | random:<density>[:seed] | dense"); s.add_argument("--blocks", default=None, help="sparse: comma list of b"); s.set_defaults(fn=cmd_search)
    g = sub.add_parser("gen"); g.add_argument("what", choices=["gemv", "stencil", "transpose", "chol", "dag", "role", "spmv"]); g.add_argument("--alg", default="chol"); g.add_argument("--place", default="cyclic"); g.add_argument("--tiles", action="store_true", help="use tilegen-vectorised tile kernels instead of the hand-written localgen ones"); g.add_argument("--grid", default="8x8"); g.add_argument("--n", type=int, default=64)
    g.add_argument("--tree", default="searched"); g.add_argument("--field", default="64x64"); g.add_argument("--T", type=int, default=10); g.add_argument("--diag", action="store_true"); g.add_argument("--pattern", default="elem:0.05", help="spmv: elem:<density> | eband:<w> | mix:<d>:<w> | plaw:<avg>[:alpha] | band:<bw> | random:<block density> | mtx:<file>"); g.add_argument("--N", type=int, default=1, help="spmv: columns of X (1 = SpMV, >1 = SpMM)"); g.add_argument("--format", default="auto", choices=["csr", "coo", "ell", "dia", "auto"], help="spmv: tile format (auto = per-tile argmin of the modelled cycles)"); g.add_argument("--mapping", default="tile", choices=["tile", "column"], help="stencil: tile = bx x by block per PE (2D 5/9-point); column = one point per PE, z as a vector (3D 6-neighbour, like 25-pt-stencil / wse-stencil)"); g.add_argument("--Z", type=int, default=64, help="stencil --mapping column: column length"); g.add_argument("--xp", default="1", help="spmv: x pipelining segments (1 = one-shot cast)"); g.add_argument("--reorder", default="none", choices=["none", "rcm", "nnzsnake"]); g.add_argument("--split", default="uniform", choices=["uniform", "nnz"])
    g.add_argument("--b", type=int, default=8); g.add_argument("--layout", default="cyclic"); g.add_argument("--dtype", default="f32"); g.add_argument("--arch", choices=["sim", "hw"], default="sim")
    g.add_argument("--mode", choices=["relay", "multicast", "segments", "ring"], default="segments", help="lowering of the multicasts (gen chol / gen dag): store-and-forward relay chains | per-source flooding + queue rebinding | pass-through static routes + queue rebinding")
    g.add_argument("--inline-dsd", dest="inline_dsd", action="store_true", help="tilegen kernels: derive DSD operands inline in the builtin call (the batch-1 form that failed on CS-3) instead of local vars")
    g.add_argument("--dsd-switch", dest="dsd_switch", action="store_true", help="tilegen kernels: emit a runtime switch over fixed-length DSDs instead of @set_dsd_length (fallback if the SDK rejects it)")
    g.add_argument("--no-stream", dest="no_stream", action="store_true", help="disable the streaming fusion (receives consumed from the fabric by the add / forwarded as they arrive)")
    g.add_argument("--trace", action="store_true", help="gen dag: compare the instruction-level executor's writes one by one with the block-level reference (localises a wrong result)")
    g.add_argument("--layers", type=int, default=1, help="gen dag: 2.5D layering, c partial copies of every accumulated block (layering.py)")
    g.add_argument("--layer-tree", dest="layer_tree", default="chain", help="gen dag --layers c: reduction tree over the layers (chain|binary|kary3|bine|twolevel2)")
    g.add_argument("--layer-mode", dest="layer_mode", default="mod", choices=["mod", "div"]); g.add_argument("--layer-shift", dest="layer_shift", default="1,0", help="dh,dw: home of layer l = home shifted by l*(dh,dw)")
    g.add_argument("--out", required=True); g.add_argument("--barrier", action="store_true", help="old carrier protocol: one WAIT-all per round of transfers, no compute/communication overlap (A/B reference)")
    g.add_argument("--materialised", action="store_true", help="tilegen kernels: batch-1 v2 emission (a fresh DSD per operand per statement execution) instead of the hoisted hand-written form")
    g.add_argument("--design", default=None, help="gen spmv: build an explicit design from spmv_extract.py --save, as <json>:<extracted|enumerated>:<reorder>"); g.add_argument("--stagger-axes", dest="stagger_axes", action="store_true", help="gen role: never post row and column receives in the same sub-step (mitigation for the CS-3 +4-word landing tear seen on two-axis receives, batch 2b)"); g.add_argument("--role-profile", dest="role_profile", action="store_true", help="gen role: tsc buckets per PE (ops vs protocol vs idle) printed by run.py"); g.add_argument("--role-barrier", dest="role_barrier", action="store_true", help="gen role: diagnostic protocol -- every sub-step waits for all outstanding microthreads (drains included)"); g.add_argument("--role-v1", dest="role_v1", action="store_true", help="gen role: protocol v1 (WAIT-all per sub-step, no prefetch) instead of v2 (next level's receives posted before this level's ops)")
    g.add_argument("--task-protocol", dest="task_protocol", action="store_true", help="carrier: batch-1 v2 segment protocol (completion task -> step task -> switch) instead of direct dispatch from the completion task; DEFAULT for gemv and stencil since batch 2 (CS-3: D hurts them 12% / 4.8%)"); g.add_argument("--direct-protocol", dest="direct_protocol", action="store_true", help="carrier: force the direct protocol D on for gemv / stencil")
    g.set_defaults(fn=cmd_gen)
    c = sub.add_parser("check"); c.add_argument("dirs", nargs="+"); c.set_defaults(fn=cmd_check)
    au = sub.add_parser("auto", help="END TO END: block equations -> search (layers, trees, shifts, block sizes) -> best design -> packages")
    au.add_argument("--alg", default="chol"); au.add_argument("--grid", default="8x8"); au.add_argument("--n", type=int, default=128); au.add_argument("--b", type=int, default=8)
    au.add_argument("--blocks", default=None, help="comma list of block sizes to search (default: just --b)"); au.add_argument("--layers", default="1,2,4"); au.add_argument("--trees", default="binary,bine,chain")
    au.add_argument("--modes", default="mod"); au.add_argument("--place", default="cyclic,mirror_band", help="comma list of placement families to search, or all"); au.add_argument("--arch", default="hw"); au.add_argument("--tiles", action="store_true", default=True)
    au.add_argument("--role", action="store_true", help="also emit the role program (one pe.csl for every PE) when the design allows it"); au.add_argument("--out", required=True)
    au.add_argument("--top", type=int, default=1, help="emit the K best distinct designs (block size / placement / layers / carrier) as separate packages + topk.json")
    au.add_argument("--no-check", dest="no_check", action="store_true", help="skip the numpy check of every candidate (the emitted package is still checked by the executor)")
    au.add_argument("--dtype", default="f32", help="f32 or f16, passed to the emitted packages")
    au.set_defaults(fn=cmd_auto)
    i = sub.add_parser("ir"); i.add_argument("what", choices=["trsm", "gemm", "reduce", "identities", "spmv", "dump"]); i.add_argument("--alg", default="chol", help="dump: chol|trsm|gemm|lu (generic scheduler) | chol_2d|chol_25d|chol_rank1|stencil (hand constructors)")
    i.add_argument("--grid", default="2x2"); i.add_argument("--n", type=int, default=16); i.add_argument("--b", type=int, default=8); i.add_argument("--place", default="cyclic"); i.add_argument("--T", type=int, default=2); i.add_argument("--out", default="experiments/ir2/ir2"); i.set_defaults(fn=cmd_ir)
    a = ap.parse_args(); a.fn(a)
