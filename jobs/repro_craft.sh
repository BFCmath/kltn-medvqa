#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_DIR:?mount the checkpoint and set MODEL_DIR}"
: "${OUT_DIR:?}" "${WORK_DIR:?}" "${HF_HOME:?}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_DIR=$(cd "$MODEL_DIR" && pwd)
[[ -f "$MODEL_DIR/config.json" ]]
MODEL_KIND=${MODEL_KIND:-hulumed-4b}
case "$MODEL_KIND" in
  hulumed-4b) MODEL_KEY=hulumed-4b ;;
  qwen3vl-8b) MODEL_KEY=qwen3vl-4b ;; # Pinned registry's generic Qwen3-VL adapter.
  *) echo "Unknown MODEL_KIND: $MODEL_KIND" >&2; exit 2 ;;
esac

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ROOT/jobs/pyshim:$ROOT:${PYTHONPATH:-}"
if [[ "$MODEL_KIND" == hulumed-4b ]]; then
  if ! python -c 'import cv2, decord, ffmpeg, imageio'; then
    pip_args=()
    if [[ -n "${WHEELS_DIR:-}" ]]; then
      pip_args=(--no-index --find-links "$WHEELS_DIR")
    fi
    python -m pip install "${pip_args[@]}" opencv-python-headless decord ffmpeg-python imageio
  fi
fi

SRC=${VQARAD_DIR:-$(python -c 'from medvqa.paths import find_dataset_dir; print(find_dataset_dir("vqa-rad-craft", "vqa_rad_closed_all.csv"))')}
SRC=$(cd "$SRC" && pwd)
IMG="$SRC/VQA_RAD_Image_Folder"
[[ -d "$IMG" && -f "$SRC/vqa_rad_closed_all.csv" ]]
OUT="$OUT_DIR/craft/$MODEL_KIND"
DATA="$WORK_DIR/repro_craft/$MODEL_KIND/data"
mkdir -p "$OUT" "$DATA"
DTYPE=${DTYPE:-fp16}
DEVICE=${DEVICE:-cuda:0}
COMMON=(--model "$MODEL_DIR" --model_name "$MODEL_KEY")
cd "$ROOT/third_party/CRAFT/VQA_RAD/text_conflict"

python - "$SRC/vqa_rad_closed_all.csv" "$DATA/binary.csv" <<'PY'
import sys
import pandas as pd

rows = pd.read_csv(sys.argv[1])
rows["img_id"] = rows["img_name"]
rows = rows[rows["answer"].astype(str).str.strip().str.lower().isin(("yes", "no"))]
rows.to_csv(sys.argv[2], index=False)
PY
python generate_wrong_candidates.py --in_csv "$DATA/binary.csv" --out_csv "$DATA/wrong.csv"
python filter_fine_grained.py "${COMMON[@]}" --in_csv "$DATA/wrong.csv" --image_root "$IMG" \
  --out_csv "$DATA/filtered.csv" --device_map "$DEVICE" --dtype "$DTYPE" --resize_max_side 672
python split_train_val.py "${COMMON[@]}" --in_csv "$DATA/filtered.csv" --val_percent 30 --seed 42 \
  --out_train "$DATA/train.csv" --out_val "$DATA/val.csv"

for position in ${POSITIONS:-before_question before_answer}; do
  work="$DATA/$position"
  dest="$OUT/$position"
  mkdir -p "$work" "$dest"
  flags=("${COMMON[@]}" --image_root "$IMG" --device "$DEVICE" --dtype "$DTYPE" \
    --trace_mode conflict --position "$position" --metrics follow_conflict)
  python layer_trace_vqarad_mm_current_fixed_fastcache.py "${flags[@]}" --data_csv "$DATA/train.csv" \
    --out "$work/trace.json" --plot_prefix "$work/trace" --scan_plan_out "$dest/scan_plan.json" \
    --scan_plan_metric follow_conflict
  python head_scan_vqarad_mm_fastcache.py "${flags[@]}" --data_csv "$DATA/train.csv" \
    --plan "$dest/scan_plan.json" --plan_out_dir "$work/headscan" --limit "${SCAN_LIMIT:-0}"
  python select_heads_merged_unique_layers.py "${COMMON[@]}" --position "$position" \
    --input_json "$work/headscan/head_scan_merged_unique_layers.json" --source results \
    --mode conflict_specific --eff_min "${EFF_MIN:-0.28}" --base_max "${BASE_MAX:-0.35}" \
    --topk "${TOPK:-50}" --out_json "$dest/heads.json" --out_csv "$dest/heads.csv"
  for variant in selected random; do
    control=()
    if [[ "$variant" == random ]]; then
      control=(--random_ablate --random_seed 0)
    fi
    python ablate_head.py "${flags[@]}" --data_csv "$DATA/val.csv" --selected_heads "$dest/heads.json" \
      --mask_scope all --keep_mode self "${control[@]}" --out_json "$work/$variant.json"
  done
  python "$ROOT/studies/repro/craft/cfr.py" "$DATA/val.csv" "$work" "$dest/cfr.json"
done
