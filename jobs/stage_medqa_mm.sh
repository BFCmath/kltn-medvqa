#!/usr/bin/env bash
set -euo pipefail
# CPU + internet. Output is MedXpertQA-derived: keep the kernel PRIVATE, never publish it.
pip install -q "huggingface_hub>=0.24" pillow pyarrow
python -m studies.competitor_sweep.staging.medqa_mm --summary "${OUT_DIR:?}/stage_summary.json"
