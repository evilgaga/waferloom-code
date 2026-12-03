#!/bin/bash
# packs everything the CS-3 login node needs for batch 2 into one zip: the hw packages (self-contained: CSL + run.py +
# json), the run order, the results template and a runner script.  Nothing else from the repo is needed on the server.
set -e
cd "$(dirname "$0")/../.."
STAMP=$(date +%Y%m%d_%H%M)
OUT=archive/batch2_hw_submit_${STAMP}.zip
rm -f "$OUT"
cat > experiments/batch2/run_all.sh <<'EOF'
#!/bin/bash
# runs every package in RUN_ORDER (packages_hw.txt order), appends one CSV row per package; keeps going on failure.
# usage: bash run_all.sh [pattern]      (pattern filters package names, e.g. role_ or tile1_)
cd "$(dirname "$0")"
CSV=results_v1/results_hw.csv; mkdir -p results_v1; [ -f $CSV ] || echo "package,max_abs_error,cycles_max,cycles_min,model,status" > $CSV
for d in $(grep -v '^#' packages_hw.txt | sed 's#experiments/batch2/##'); do
  name=$(basename $d); [ -n "$1" ] && [[ "$name" != *$1* ]] && continue
  grep -q "^$name," $CSV && { echo "skip $name (done)"; continue; }
  echo "=== $name"; ( cd $d && bash build.sh > run.log 2>&1 ); rc=$?
  if [ $rc -ne 0 ]; then err=$(grep -m1 -i "error" $d/run.log | tr ',' ';' | cut -c1-200); echo "$name,,,,,FAIL: $err" >> $CSV; tail -3 $d/run.log; continue; fi
  e=$(grep "max abs error" $d/run.log | awk '{print $NF}'); c=$(grep "^cycles:" $d/run.log)
  cmax=$(echo "$c" | awk '{print $3}'); cmin=$(echo "$c" | awk '{print $5}'); model=$(echo "$c" | awk -F'model: ' '{print $2}')
  echo "$name,$e,$cmax,$cmin,$model,ok" >> $CSV; echo "$name: err $e cycles $cmax/$cmin model $model"
done
EOF
zip -qr "$OUT" experiments/batch2/hw experiments/batch2/README.md experiments/batch2/RUN_ORDER.md experiments/batch2/packages_hw.txt experiments/batch2/results_v1 experiments/batch2/run_all.sh -x '*/run.log' '*/out/*' '*.npy'
echo "$OUT  ($(unzip -l "$OUT" | tail -1))"
