#!/bin/bash
# baselines/run_all.sh -- build + run every official baseline in packages.txt, one CSV row each; keeps going on failure.
#   RUN_TARGET=sim bash run_all.sh [pattern]     # simulator: official_timed (csl-examples v1.4.0 dialect)
#   RUN_TARGET=hw  bash run_all.sh [pattern]     # hardware:  official_timed_v2.10 (the dialect batch 1/2 compiled with)
# Each build.sh is "cslc ... && cs_python run.py --name out" exactly like our packages, so the appliance-mode port
# (run_batch_hw.sh: SdkCompiler + pybind->client shim) applies unchanged: point it at <dir> with the env of the line.
# Output lines parsed:  "max abs error vs numpy: E"   and   "cycles: max M min m | model: -"
cd "$(dirname "$0")"
TARGET=${RUN_TARGET:-sim}
case $TARGET in sim) SRC=official_timed;; hw) SRC=official_timed_v2.10;; *) echo "RUN_TARGET must be sim or hw"; exit 1;; esac
CSV=results/baselines_${TARGET}.csv; mkdir -p results logs
[ -f $CSV ] || echo "name,dir,config,max_abs_error,cycles_max,cycles_min,cycles2_max,status" > $CSV
grep -v '^#' packages.txt | grep -v '^\s*$' | while read -r name dir env; do
  [ -n "$1" ] && [[ "$name" != *$1* ]] && continue
  grep -q "^$name," $CSV && { echo "skip $name (done)"; continue; }
  echo "=== $name  ($SRC/$dir  $env)"
  log=logs/${name}_${TARGET}.log
  ( cd $SRC/$dir && env $env bash build.sh ) > $log 2>&1; rc=$?
  if [ $rc -ne 0 ]; then err=$(grep -m1 -i "error" $log | tr ',' ';' | cut -c1-200); echo "$name,$dir,$env,,,,,FAIL: $err" >> $CSV; tail -3 $log; continue; fi
  e=$(grep "max abs error" $log | awk '{print $NF}'); c=$(grep "^cycles:" $log)
  cmax=$(echo "$c" | awk '{print $3}'); cmin=$(echo "$c" | awk '{print $5}'); c2=$(grep "^cycles2" $log | awk '{print $NF}' | head -1)
  c2=$(grep "^cycles2" $log | sed 's/.*max \([0-9]*\).*/\1/')
  echo "$name,$dir,$env,$e,$cmax,$cmin,$c2,ok" >> $CSV; echo "$name: err $e cycles $cmax/$cmin ${c2:+compute-window $c2}"
done
echo "results: $CSV   logs: logs/*_${TARGET}.log"
