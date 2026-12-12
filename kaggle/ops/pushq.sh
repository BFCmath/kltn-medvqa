#!/usr/bin/env bash
# Push kernels in order, retrying every 5 min while the account is at Kaggle's limit of
# 2 concurrent GPU sessions. Usage: kaggle/ops/pushq.sh kltn-sweep-medr2-4bi-a [...]
cd "$(dirname "$0")/../.."
KAGGLE=${KAGGLE:-../tools/kaggle4}   # IPv4-forced kaggle CLI wrapper
for name in "$@"; do
  while true; do
    out=$($KAGGLE kernels push -p kaggle/experiments/$name 2>&1 | grep -v Warning | tail -1)
    echo "$(date +%H:%M) $name: $out"
    case "$out" in *successfully*) break;; *"GPU session"*) sleep 300;; *) echo "giving up on $name"; break;; esac
  done
done
