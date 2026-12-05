# GEMV tree ((0+*(1+*2))+*(*(3+*(*4+5))+(*6+7))) 8x8 M=N=64 f16 LEAN
WSE-3 (SDK 1.4) interpreter-style output.  No switch positions; every route has ONE rx direction.
Dataflow kernels use the 8-color store-and-forward relay scheme (two parity colors per direction);
the 3D kernel uses chain colors.  Each PE binds <= 6 receive colors to input queues 2..7
and <= 6 send colors to output queues 2..7 (only used queues are initialized);
microthreads 2..7 round-robin per WAIT round (<= 6 outstanding).  Completion = one task per
queue + bitmask + re-checkable WAIT.  Program length 6 instructions, uniform store 80 words.
