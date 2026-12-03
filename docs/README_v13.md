# v13 — the v12-report asks

1. SIM-tree emission style: localgen now emits `const` file-scope DSDs and const-bound increments for the
   simulator target, `var`/inline for hardware (Decls(style)).  Expect sim meshgemm back to ~12.1k and a few
   % on every sim kernel.  Hardware tree unchanged in style.
2. localgen f16: MeshGEMM f16 uses localgen for both trees — sim = mem4d outer with @fmulh/@faddh (the 6,890
   form), hw = row-@fmach (DSR/@map with fmach not yet validated, so the generator falls back).
3. multicast carrier: the queue-budget / async-op splitter is in (every PE <= 6 receive colors and <= 6
   async ops per sub-step, flood-drain scratch receives).  2D Cholesky on it passes the executor
   (9.5e-7) and is shipped as hw/out_chol_8x8_multicast (unchanged vs v12 apart from F12).  The 2.5D
   multicast still deadlocks in the executor.  Traced: a two-PE wait cycle (4,3) <-> (4,4) on
   row-src3/row-src4 in row 4; send/receive counts per step match exactly, so a receive on that color
   must have consumed a payload belonging to a different step (queue-rebind bookkeeping under flood-drain).
   Not shipped until the executor proves every receive consumes its own step's payload.
4. 21 outputs, selfcheck/lint/brace/numpy OK, NOT compiled.
