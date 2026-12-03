#!/bin/bash
# sim6: SDK-simulator runs (no cluster coordinator).  build.sh of every package is "cslc ... && cs_python run.py --name out";
# without --cmaddr, cs_python runs the simulator, so build.sh as shipped IS the simulator invocation.
#   DIALECT=hw  bash run_all.sh [pattern]   # sim6/hw/<pkg>: appliance dialect (the server's cslc)        -> results_v1/results_sim_hwdialect.csv
#   DIALECT=sim bash run_all.sh [pattern]   # sim6/sim/<pkg>: SDK 1.4.0 dialect (.fabric_color on DSDs)   -> results_v1/results_sim_simdialect.csv
#   CALIB=1     bash run_all.sh [pattern]   # calibration set: the EXISTING directories listed in calib.csv (the copies that
#                                           # produced the CS-3 numbers; nothing regenerated) -> results_v1/results_sim_calib.csv
# One run per package (the simulator is deterministic: batch1 sim reps were bit-identical); REP=2 adds a second CSV.
cd "$(dirname "$0")"; ROOT=$(cd ../.. && pwd)
mkdir -p results_v1
if [ "$CALIB" = 1 ]; then
  CSV=results_v1/results_sim_calib${REP:+_rep$REP}.csv
  [ -f $CSV ] || echo "package,dir,hw_cycles,sim_max_abs_error,sim_cycles_max,sim_cycles_min,model,status" > $CSV
  grep -v '^package' calib.csv | while IFS=, read -r name dir hw src; do
    [ -n "$1" ] && [[ "$name" != *$1* ]] && continue
    grep -q "^$name," $CSV && { echo "skip $name (done)"; continue; }
    d=$ROOT/$dir; [ -d $d ] || { echo "$name,$dir,$hw,,,,,MISSING DIR" >> $CSV; echo "missing $d"; continue; }
    echo "=== $name  ($dir, CS-3 $hw)"; ( cd $d && bash build.sh > run_sim.log 2>&1 ); rc=$?
    if [ $rc -ne 0 ]; then err=$(grep -m1 -i "error" $d/run_sim.log | tr ',' ';' | cut -c1-200); echo "$name,$dir,$hw,,,,,FAIL: $err" >> $CSV; tail -3 $d/run_sim.log; continue; fi
    e=$(grep "max abs error" $d/run_sim.log | awk '{print $NF}'); c=$(grep "^cycles:" $d/run_sim.log)
    cmax=$(echo "$c" | awk '{print $3}'); cmin=$(echo "$c" | awk '{print $5}'); model=$(echo "$c" | awk -F'model: ' '{print $2}')
    echo "$name,$dir,$hw,$e,$cmax,$cmin,$model,ok" >> $CSV; echo "$name: err $e sim $cmax/$cmin  CS-3 $hw"
  done
  exit 0
fi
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
