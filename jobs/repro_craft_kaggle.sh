#!/usr/bin/env bash
# Kaggle wrapper for jobs/repro_craft.sh. MODEL_KIND=hulumed-4b mounts the staged snapshot
# (kernel source phandai/kltn-stage-hulumed-4b); qwen3vl-8b uses the Kaggle model 8b-instruct.
set -euo pipefail
MODEL_KIND=${MODEL_KIND:-hulumed-4b}
if [[ "$MODEL_KIND" == hulumed-4b ]]; then
  MODEL_DIR=$(dirname "$(find /kaggle/input -path '*hulumed-4b*' -name config.json | head -1)")
else
  MODEL_DIR=$(python -c "from medvqa.paths import find_model_dir as f; print(f('8b-instruct'))")
fi
export MODEL_DIR MODEL_KIND
nvidia-smi --query-gpu=name,memory.total --format=csv || true
exec bash jobs/repro_craft.sh
