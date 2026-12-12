#!/usr/bin/env bash
# Kaggle wrapper for jobs/repro_hdas.sh: resolve the mounted model and datasets.
# Mounts: --model qwen-lm/qwen2.5-vl/transformers/7b-instruct/1
#         --dataset nguyenan301/slake-medical-vqa --dataset phandai/vqa-rad-craft
set -euo pipefail
MODEL_DIR=$(python -c "from medvqa.paths import find_model_dir as f; print(f('7b-instruct'))")
SLAKE=$(find /kaggle/input -type d -name Slake1.0 | head -1)
RAD=$(dirname "$(find /kaggle/input -name vqa_rad_closed_all.csv | head -1)")
export MODEL_DIR SLAKE_TEST="$SLAKE/test.json" SLAKE_IMAGES="$SLAKE/imgs" \
       VQARAD_TEST="$RAD/vqa_rad_closed_all.csv" VQARAD_IMAGES="$RAD/VQA_RAD_Image_Folder"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
exec bash jobs/repro_hdas.sh
