#!/bin/bash
# batch 4: runs every package in packages_hw.txt order; run it twice (REP=1, REP=2) so the CSV holds both runs, appends one CSV row per package; keeps going on failure.
# usage: bash run_all.sh [pattern]      (pattern filters package names, e.g. role_ or tile1_)
cd "$(dirname "$0")"
CSV=results_v1/results_hw${REP:+_rep$REP}.csv; mkdir -p results_v1; [ -f $CSV ] || echo "package,max_abs_error,cycles_max,cycles_min,model,status" > $CSV
for d in $(grep -v '^#' packages_hw.txt | sed 's#^#hw/#'); do
  name=$(basename $d); [ -n "$1" ] && [[ "$name" != *$1* ]] && continue
  grep -q "^$name," $CSV && { echo "skip $name (done)"; continue; }
  echo "=== $name"; ( cd $d && bash build.sh > run.log 2>&1 ); rc=$?
  if [ $rc -ne 0 ]; then err=$(grep -m1 -i "error" $d/run.log | tr ',' ';' | cut -c1-200); echo "$name,,,,,FAIL: $err" >> $CSV; tail -3 $d/run.log; continue; fi
  e=$(grep "max abs error" $d/run.log | awk '{print $NF}'); c=$(grep "^cycles:" $d/run.log)
  cmax=$(echo "$c" | awk '{print $3}'); cmin=$(echo "$c" | awk '{print $5}'); model=$(echo "$c" | awk -F'model: ' '{print $2}')
  echo "$name,$e,$cmax,$cmin,$model,ok" >> $CSV; echo "$name: err $e cycles $cmax/$cmin model $model"
done
