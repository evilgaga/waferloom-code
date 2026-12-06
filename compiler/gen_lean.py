import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Lean-carrier (straight-line) outputs for the fine-grained kernels: Cholesky (block-cyclic relay, official rank-1),
TRSM, GEMV interp-chain -- 8x8, both trees."""
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, dataflow as DF, expand_df, emit_interp, emit_df_unrolled
import make_initial_store as MIS
DF.LITE = False
BSS_WARN_WORDS = 4096      # 16 KB of store: above this the 2026-05 hw toolchain ran out of .bss on every batch-2 package tried


def build(S, out, arch, kind, n, matvec_dims=None, dtype="f32", layout="cyclic", extra=None, mode="relay"):
    """mode: relay     store-and-forward chains, 8 colors, every hop re-sent by the PE's program
             ring      full-line floods on ring-switched colours (3-6 colours for the cyclic family), static queues
             multicast per-source flooding colors (h + w), runtime queue rebinding, non-destinations drain to scratch
             segments  pass-through static routes per (step, comm), runtime queue rebinding (pool of 6)"""
    F.ARCH = "wse3-sim-1.4"; F.POSITIONS_PER_COLOR = 1
    if mode == "ring": F.set_arch("wse3-hw")        # 4-position RING switches (hardware probe 2026-11-06)
    requested = mode; fallback_note = None; fab = [None]
    def _expand(mode):
        fab[0] = None
        if mode == "relay":
            ex = expand_df.expand_dataflow(S); ok, res, color_of = expand_df.validate(ex, verbose=False); assert ok, res
        elif mode == "ring":
            ex = expand_df.expand_dataflow_ring(S); ok, res, f_ = expand_df.validate_ring(ex, verbose=False); assert ok, res
            color_of = f_.color_of; fab[0] = f_
        elif mode == "multicast":
            assert S.h + S.w <= 21, f"per-source colours: h + w = {S.h + S.w} > 21"
            ex = expand_df.expand_dataflow_multicast(S); ok, res, color_of = expand_df.validate_multicast(ex, verbose=False); assert ok, res
        elif mode == "segments":
            ex = expand_df.expand_dataflow_segments(S, dynamic_queues=True); ok, res, color_of = expand_df.validate(ex, verbose=False); assert ok, res
            qok, qinfo = expand_df.segment_queue_check(ex, color_of); assert qok, f"queue budget: {qinfo}"
        else: raise ValueError(mode)
        return ex, color_of
    distinct_note = None
    try:
        try:
            ex, color_of = _expand(mode)
        except AssertionError as e:
            # phase fusion (2026-12-02): distinct colours per (source PE, step) can exceed the 6 output queues of a PE
            # (two fields x four directions); retry with shared colours (serialised on the queue) before any fallback
            if mode == "segments" and F.DISTINCT_SOURCE_COLORS and "queue budget" in str(e):
                F.DISTINCT_SOURCE_COLORS = False          # restored at the end of build(): the fabric allocation below must match
                ex, color_of = _expand(mode); distinct_note = f"distinct source colours exceeded the queue budget ({str(e)[:80]}); shared colours"
                print("  NOTE: " + distinct_note)
            else: raise
    except AssertionError as e:
        # graceful degradation (2026-11-26): a lowering that runs out of fabric resources (colours: 21 routable;
        # queues: 6) falls back to the relay lowering, which needs 8 colours and never splits a step
        msg = str(e)
        if mode != "relay" and ("colors" in msg or "colours" in msg or "queue budget" in msg):
            fallback_note = f"{requested} lowering infeasible ({msg[:160]}); fell back to relay"
            print("  NOTE: " + fallback_note); mode = "relay"; ex, color_of = _expand("relay")
        else: raise
    S.stale_blocks = getattr(ex, "stale", set())          # memory copies left stale by streaming forwards: not compared
    f = fab[0]
    if f is None: f = F.Fabric(S.h, S.w); f.allocate([ex.streams], auto_split=False)
    emit_interp.STMT_KERNELS = list(getattr(S, "stmt_kernels", [])); emit_interp.STMT_KERNEL_OF = dict(getattr(S, "stmt_kernel_of", {}))
    # Sparse metadata blocks have variable, often odd, lengths. Packed FP16
    # fabric transfers need an even half-element offset (batch16 SDK 2.10
    # regression: offset 685 corrupts a reduction; 684 is exact). Align before
    # assigning offsets so instructions, host inputs and references agree.
    store_alignment = 2 if dtype == "f16" and kind == "spmv" else 1
    emit_interp.STORE_MAPS = {}; tables, stores, qmaps = emit_interp.program_df(ex, color_of, S.b, store_alignment=store_alignment)
    tiles = list(getattr(S, "tiles", {}).values()) or None
    info = emit_df_unrolled.emit(S.h, S.w, f, tables, stores, qmaps, out, f"{S.name} LEAN (straight-line)", arch=arch, matvec_dims=matvec_dims, dtype=dtype, tiles=tiles)
    # .bss budget (batch 2 CS-3, 2026-11-27): unrolled packages with store_words 5,120-5,504 (line_gemm_1x8_n64, chol_25d n=128)
    # failed to link (.bss OOM) while 3,008 (chol n=128) linked; a PE has 48 KB and the store alone is 4 B/word
    maxstore = max(stores.values()) if stores else 0
    if maxstore > BSS_WARN_WORDS:
        print(f"  NOTE: store_words {maxstore} > {BSS_WARN_WORDS}: this unrolled package will probably not link on CS-3 (.bss OOM, batch 2 bug #3); use the role carrier (wc.py gen role) at this size")
    if extra: extra(out, tables, stores, info)
    else: MIS.make(kind, S.h, S.w, n, S.b, out, layout=layout, S=S)
    # DAG-model predictions for this lowering (relay = store-and-forward chains; the other modes are pass-through)
    try:
        import cost_dag as CD
        m = json.load(open(f"{out}/model.json")) if os.path.exists(f"{out}/model.json") else {}
        rl = (mode == "relay")
        m["step_model_relay"] = m.get("predicted_cycles")
        m["dag_lean"] = CD.simulate(S, 10, 1, 30, relay=rl, HOP_PT=5, contention=True)
        m["dag_relay_interp"] = CD.simulate(S, 300, 20, 200, relay=rl)
        m["dag_lean_barrier"] = CD.simulate(S, 10, 1, 30, relay=rl, HOP_PT=5, contention=True, overlap=False)
        m["predicted_cycles"] = CD.predict(S); m["lowering"] = mode; m["overlap"] = emit_interp.OVERLAP; m["streaming"] = getattr(ex, "fusion", None)
        m["note"] = "predicted_cycles = cost_dag.predict (the one model, fit_unified constants; repeated bodies priced over all repetitions); dag_lean* = the earlier lean-constant DAG, kept for reference"
        json.dump(m, open(f"{out}/model.json", "w"))
    except Exception as e: print("model.json: DAG prediction skipped:", e)
    F.DISTINCT_SOURCE_COLORS = True
    if arch == "wse3-hw": open(f"{out}/HW_DIALECT", "w").write("")
    json.dump({"mode": mode, "requested_mode": requested, "fallback": fallback_note, "colours": distinct_note, "colors": info["colors"], "classes": info["classes"], "prog": info["maxlen"]}, open(f"{out}/lowering.json", "w"))
    print(f"{out}: mode={mode} classes={info['classes']} colors={info['colors']} prog={info['maxlen']}")
if __name__ == "__main__":
  for arch, tree in (("wse3-sim-1.4", "sim"), ("wse3-hw", "hw")):
      for n in (64, 128):
          build(DF.chol_2d(8, 8, n, 8), f"{_ROOT}/experiments/chol_3col/{tree}/col3_chol_cyclic_lean_8x8_{n}_f32", arch, "chol", n)
      build(DF.trsm_2d(8, 8, 64, 64, 8), f"{_ROOT}/experiments/chol_3col/{tree}/col3_trsm_cyclic_lean_8x8_64_f32", arch, "trsm", 64)
