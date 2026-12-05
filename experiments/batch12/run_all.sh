#!/bin/bash
# batch12: SDK-simulator runs (no cluster coordinator).  build.sh of every package is "cslc ... && cs_python run.py --name out";
# without --cmaddr, cs_python runs the simulator, so build.sh as shipped IS the simulator invocation.
#   DIALECT=hw  bash run_all.sh [pattern]   # batch12/hw/<pkg>: appliance dialect (the server's cslc)        -> results_v1/results_sim_hwdialect.csv
#   DIALECT=sim bash run_all.sh [pattern]   # batch12/sim/<pkg>: SDK 1.4.0 dialect (.fabric_color on DSDs)   -> results_v1/results_sim_simdialect.csv


# One run per package (the simulator is deterministic: batch1 sim reps were bit-identical); REP=2 adds a second CSV.
cd "$(dirname "$0")"; ROOT=$(cd ../.. && pwd)
mkdir -p results_v1
D=${DIALECT:-hw}; LIST=packages_$D.txt
CSV=results_v1/results_sim_${D}dialect${REP:+_rep$REP}.csv
[ -f $CSV ] || echo "package,max_abs_error,cycles_max,cycles_min,model,status" > $CSV
for name in $(grep -v '^#' $LIST); do
  d=$D/$name; [ -n "$1" ] && [[ "$name" != *$1* ]] && continue
  grep -q "^$name," $CSV && { echo "skip $name (done)"; continue; }
  echo "=== $name"; ( cd $d && bash build.sh > run.log 2>&1 ); rc=$?
  if [ $rc -ne 0 ]; then err=$(grep -m1 -i "error" $d/run.log | tr ',' ';' | cut -c1-200); echo "$name,,,,,FAIL: $err" >> $CSV; tail -3 $d/run.log; continue; fi
  e=$(grep "max abs error" $d/run.log | awk '{print $NF}'); c=$(grep "^cycles:" $d/run.log)
  cmax=$(echo "$c" | awk '{print $3}'); cmin=$(echo "$c" | awk '{print $5}'); model=$(echo "$c" | awk -F'model: ' '{print $2}')
  echo "$name,$e,$cmax,$cmin,$model,ok" >> $CSV; echo "$name: err $e cycles $cmax/$cmin model $model"
done
