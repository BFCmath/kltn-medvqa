#!/usr/bin/env bash
# Block until one of the named kernels (or a control-plane kltn-* job) reaches a terminal state
# not reported before, print it, and exit. State: $STATE (default ~/.kltn-kaggle/seen.txt).
# Usage: kaggle/ops/watch.sh kltn-sweep-medvigil-4bi-a [...]
STATE=${STATE:-$HOME/.kltn-kaggle/seen.txt}; mkdir -p "$(dirname "$STATE")"; touch "$STATE"
OWNER=${OWNER:-phandai}
cd "$(dirname "$0")/../.."
KAGGLE=${KAGGLE:-../tools/kaggle4}
while true; do
  new=""
  for line in $(curl -s 127.0.0.1:8775/api/jobs 2>/dev/null | python3 -c "
import json,sys
try: jobs=json.load(sys.stdin)['jobs']
except Exception: jobs=[]
for j in jobs:
  n=j['experiment_name']
  if n.startswith(('kltn-sweep','kltn-repro','kltn-stage')) and j['status'] in ('succeeded','failed','cancelled'): print(f\"cp:{n}={j['status']}\")"); do
    grep -qx "$line" "$STATE" || new="$new $line"; done
  for k in "$@"; do
    s=$($KAGGLE kernels status $OWNER/$k 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*' | tail -1)
    case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) line="k:$k=$s"; grep -qx "$line" "$STATE" || new="$new $line";; esac
  done
  if [ -n "$new" ]; then for x in $new; do echo "$x" | tee -a "$STATE"; done; exit 0; fi
  sleep 150
done
