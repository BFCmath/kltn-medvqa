#!/usr/bin/env bash
set -euo pipefail
# Build this job with tools/make_kernel.py --accelerator cpu and internet enabled.
python -m studies.competitor_sweep.staging.echobench --summary "${OUT_DIR:?}/stage_summary.json"
