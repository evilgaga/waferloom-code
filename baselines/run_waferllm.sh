#!/bin/bash
# baselines/run_waferllm.sh -- WaferLLM (OSDI'25) hand-written MeshGEMM / MeshGEMV at OUR configurations.
#   bash run_waferllm.sh gemm        # MeshGEMM: 8x8 64^3, 128^3, 256^3;  256x256 4096^3   (f16 is fixed in WaferLLM)
#   bash run_waferllm.sh gemv        # MeshGEMV: 8x8 64, 128, 256, 512;   256x256 4096 (group_num 1)
#   WLLM_SINGLE=1 bash run_waferllm.sh gemm   # one timed iteration (warmup 0, repeat 1): the same window as our
#                                              # packages.  Default = WaferLLM's own 5/50 (gemm) and 10/100 (gemv):
#                                              # per-iteration steady state (that is where 238.6 for n=64 came from).
# WaferLLM's device path = SdkCompiler cloud compile (compile.py --mode device) + appliance SdkRuntime launcher
# (launch_device.py), i.e. the same appliance mode as run_batch_hw.sh; sim path = run_sim.sh with cslc/cs_python.
# Record from each log: "Mean cycle count", "Max Cycle count" (max over PEs of end - min start over PEs, divided by the
# repeat count), "max rel err".  Keep the two windows in separate columns of results/waferllm.csv, never mixed.
set -e
cd "$(dirname "$0")/waferllm_sdk2.10"
what=${1:-gemm}; MODE=${WLLM_MODE:-device}         # WLLM_MODE=sim for the simulator (run_sim.sh)
CSV=../results/waferllm.csv; mkdir -p ../results ../logs
[ -f $CSV ] || echo "kernel,P,M,K_or_group,N,window,mean_cycle,max_cycle,max_rel_err,status" > $CSV
if [ "$WLLM_SINGLE" = 1 ]; then
  # patch the timing launch to one iteration (restored at exit)
  for f in MeshGEMM/launch_device.py MeshGEMM/launch_sim.py MeshGEMV/launch_device.py MeshGEMV/launch_sim.py; do
    [ -f $f ] && cp $f $f.orig && sed -i -E 's/total_warmup_times, total_repeat_times = [0-9]+, [0-9]+/total_warmup_times, total_repeat_times = 0, 1/' $f
  done
  trap 'for f in MeshGEMM/launch_device.py MeshGEMM/launch_sim.py MeshGEMV/launch_device.py MeshGEMV/launch_sim.py; do [ -f $f.orig ] && mv $f.orig $f; done' EXIT
  window=single
else window=steady; fi
run() { # kernel dir args...
  local k=$1 d=$2; shift 2
  local log=../logs/wllm_${k}_$(echo "$*" | tr ' ' '_')_${window}.log
  echo "=== WaferLLM $k $* ($window, $MODE)"
  ( cd $d && bash run_${MODE}.sh "$@" ) > $log 2>&1 || { echo "$k,$*,$window,,,,FAIL" | tr ' ' ','>> $CSV; tail -3 $log; return; }
  mean=$(grep "Mean cycle count" $log | awk '{print $NF}'); mx=$(grep "Max Cycle count" $log | awk '{print $NF}'); err=$(grep "max rel err" $log | awk '{print $NF}')
  echo "$k,$(echo "$*" | tr ' ' ','),$window,$mean,$mx,$err,ok" >> $CSV; echo "  mean $mean max $mx err $err"
}
if [ "$what" = gemm ]; then
  for cfg in "8 64 64 64" "8 128 128 128" "8 256 256 256" "256 4096 4096 4096"; do run gemm MeshGEMM $cfg; done
else
  for cfg in "8 64 64 1" "8 128 128 1" "8 256 256 1" "8 512 512 1" "256 4096 4096 1"; do run gemv MeshGEMV $cfg; done
fi
echo "results: results/waferllm.csv"
