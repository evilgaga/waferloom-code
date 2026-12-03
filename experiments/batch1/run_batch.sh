#!/bin/bash
# Build and run a list of generated packages on the SDK machine; collect the two result lines per package.
#   usage:  bash run_batch.sh packages.txt [CMADDR]
#   packages.txt: one package directory per line (relative to the wafer_compiler root or absolute)
#   CMADDR: the CS-3 address (ip:port) -> run on hardware; omit -> SDK simulator
# Output: results.csv  (package, max_abs_error, cycles_max, cycles_min, model, status) and one log per package.
set -u
LIST=$1; CM=${2:-}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$(dirname "$0")/results.csv
[ -f "$OUT" ] || echo "package,max_abs_error,cycles_max,cycles_min,model,status" > "$OUT"
while read -r d; do
  [ -z "$d" ] && continue; case "$d" in \#*) continue;; esac
  dir="$d"; [ -d "$dir" ] || dir="$ROOT/$d"
  name=$(basename "$dir"); log="$(dirname "$0")/$name.log"
  echo "=== $name"
  ( cd "$dir" && rm -rf out && cslc ./layout.csl --arch wse3 --fabric-dims=15,10 --fabric-offsets=4,1 --memcpy --channels=1 -o out \
      && if [ -n "$CM" ]; then cs_python run.py --name out --cmaddr "$CM"; else cs_python run.py --name out; fi ) > "$log" 2>&1
  st=$?
  err=$(grep -o "max abs error over expected blocks: [0-9.e+-]*" "$log" | awk '{print $NF}')
  cyc=$(grep -o "cycles: max [0-9]* min [0-9]*" "$log"); mx=$(echo "$cyc" | awk '{print $3}'); mn=$(echo "$cyc" | awk '{print $5}')
  model=$(grep -o "model: [0-9.A-Za-z]*" "$log" | awk '{print $2}')
  echo "$name,${err:-},${mx:-},${mn:-},${model:-},$([ $st -eq 0 ] && echo ok || echo FAIL)" >> "$OUT"
  tail -2 "$log"
done < "$LIST"
echo; echo "results in $OUT"
