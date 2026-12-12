#!/usr/bin/env bash
# Kaggle wrapper for jobs/repro_hdas.sh: resolve the mounted model and datasets.
# Mounts: --model qwen-lm/qwen2.5-vl/transformers/7b-instruct/2
#         --dataset nguyenan301/slake-medical-vqa --dataset phandai/vqa-rad-craft
set -euo pipefail
MODEL_DIR=$(python -c "from medvqa.paths import find_model_dir as f; print(f('7b-instruct'))")
# The Kaggle mirror's preprocessor_config.json names Qwen2_5_VLImageProcessor, a class that
# transformers does not have; build a symlinked copy of the checkpoint with that file patched.
PATCHED="$WORK_DIR/qwen25vl7b"
mkdir -p "$PATCHED"
for f in "$MODEL_DIR"/*; do ln -sf "$f" "$PATCHED/"; done
python - "$MODEL_DIR/preprocessor_config.json" "$PATCHED/preprocessor_config.json" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1]))
cfg["image_processor_type"] = "Qwen2VLImageProcessor"
cfg.setdefault("processor_class", "Qwen2_5_VLProcessor")
os.remove(sys.argv[2]) if os.path.lexists(sys.argv[2]) else None
json.dump(cfg, open(sys.argv[2], "w"), indent=2)
print("patched preprocessor_config:", {k: cfg[k] for k in ("image_processor_type", "processor_class")})
PY
MODEL_DIR="$PATCHED"
SLAKE=$(find /kaggle/input -type d -name Slake1.0 | head -1)
RAD=$(dirname "$(find /kaggle/input -name vqa_rad_closed_all.csv | head -1)")
export MODEL_DIR SLAKE_TEST="$SLAKE/test.json" SLAKE_IMAGES="$SLAKE/imgs" \
       VQARAD_TEST="$RAD/vqa_rad_closed_all.csv" VQARAD_IMAGES="$RAD/VQA_RAD_Image_Folder"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
exec bash jobs/repro_hdas.sh
