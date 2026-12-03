# spada_test v2 (after the SpaDA run report)
* meshgemm, 3d: regenerated with the NON-BLOCKING idiom (completion r = receive(...); completion s = send(...);
  compute; await all) — the symmetric blocking `await send` chains were the deadlock. 3d also sends the two
  quarters on two streams (east0/east1) so that no two concurrent ops share an output queue.
  Hosts: reuse the run.py you wrote from metadata.json (unchanged layout/data conventions).
* trsm: unchanged (stalls after the first multicast step on the SDK run).
* out_probe: minimal 1x4 reproduction of the trsm pattern — one channel reused over three phases, each
  PE switching from receiver to sender (switch positions).  Expected result: v[k] = inp[k] + sum_{s<k} inp[s].
  If this stalls at phase 2, the fault is SpaDA's multi-phase switch-advance generation; if it passes,
  the trsm fault is in my .sptl (then compare its routing against out_probe's).
