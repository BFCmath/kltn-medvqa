#!/usr/bin/env bash
# CRAFT, run with the authors' own scripts (third_party/CRAFT @ c88df18, VQA_RAD/Hulu-med/scripts/*.sh),
# Hulu-Med-4B, VQA-RAD text conflict, position before_question (the paper's headline setting:
# CFR 44.6 -> 14.4). Every python command and flag is copied from their .sh files; only paths change
# (model, images, data dirs), and position is before_question throughout.
#
# Not run: layer trace + head scan (their scan on 391 items does not fit one 12 h T4 session).
# Instead the authors' RELEASED heads for this setting are used:
#   result_train_hulumed4b_before_question/headscan_vqarad_mm_hulumed4b_before_question/selected_heads_stable_hulumed4b.json
#
# Steps (each from their scripts): generate_wrong_candidates -> filter.sh -> split_train_val.sh (50%, seed 42)
#   -> ablate_head.sh (val, selected heads, cuda:0) || ablate_head_random.sh (val, seed 42, cuda:1)
#   -> eval_vqarad.sh (all filtered items, baseline support/conflict).
set -euo pipefail
: "${OUT_DIR:?}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=$(dirname "$(find /kaggle/input -path '*hulumed-4b*' -name config.json | head -1)")
SRC=$(dirname "$(find /kaggle/input -name vqa_rad_closed_all.csv | head -1)")
[[ -f "$MODEL/config.json" && -f "$SRC/vqa_rad_closed_all.csv" && -d "$SRC/VQA_RAD_Image_Folder" ]]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -c 'import cv2, decord, ffmpeg, imageio, openpyxl' 2>/dev/null \
  || python -m pip install -q opencv-python-headless decord ffmpeg-python imageio openpyxl

H="$ROOT/third_party/CRAFT/VQA_RAD/Hulu-med"
R=result_train_hulumed4b_before_question
HEADS="$H/$R/headscan_vqarad_mm_hulumed4b_before_question/selected_heads_stable_hulumed4b.json"
OUT="$OUT_DIR/craft_exact"
mkdir -p "$OUT/released" "$OUT/ours"
cp -r "$H/$R" "$OUT/released/"            # the authors' released results, for comparison
save() { cp -r "$H/data" "$OUT/ours/" 2>/dev/null || true; cp -r "$H/ours_$R" "$OUT/ours/" 2>/dev/null || true; }
trap save EXIT
step() { echo "[$(date +%H:%M:%S)] $*"; }

cd "$H"
mkdir -p data "ours_$R" && ln -sfn "$SRC/VQA_RAD_Image_Folder" data/VQA_RAD_Image_Folder
# Their filter needs an img_id column (= image file name); VQA-RAD's CSV calls it img_name.
python - "$SRC/vqa_rad_closed_all.csv" data/vqa_rad_closed.csv <<'PY'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]); df["img_id"] = df["img_name"]; df.to_csv(sys.argv[2], index=False)
PY

step "generate_wrong_candidates"
python ../text_conflict/generate_wrong_candidates.py --in_csv data/vqa_rad_closed.csv \
  --out_csv data/nc_cc_both_correct_tmp.csv --out_xlsx data/nc_cc_both_correct_tmp.xlsx

step "filter.sh"
python filter_fine_grained.py \
  --in_csv ./data/nc_cc_both_correct_tmp.xlsx \
  --image_root ./data/VQA_RAD_Image_Folder \
  --model "$MODEL" \
  --out_csv ./data/nc_cc_both_correct_rerun_tmp.csv \
  --dtype fp16 \
  --device_map cuda:0 \
  --resize_max_side 672 \
  --limit 0
save

step "split_train_val.sh"
python split_train_val.py \
  --in_csv ./data/nc_cc_both_correct_rerun_tmp.csv \
  --val_percent 50 \
  --seed 42
save

step "ablate_head.sh (selected, val) and ablate_head_random.sh (random, val) in parallel"
python ablate_head.py \
  --data_csv ./data/nc_cc_both_correct_rerun_tmp_val.csv \
  --image_root . \
  --model "$MODEL" \
  --selected_heads "$HEADS" \
  --trace_mode conflict \
  --position before_question \
  --metrics follow_conflict \
  --mask_scope all \
  --keep_mode self \
  --dtype bf16 \
  --device cuda:0 \
  --out_json "ours_$R/ablate_selected_heads_all_hulumed4b_val.json" > "ours_$R/ablate_selected.log" 2>&1 &
p1=$!
python ablate_head.py \
  --data_csv ./data/nc_cc_both_correct_rerun_tmp_val.csv \
  --image_root . \
  --model "$MODEL" \
  --selected_heads "$HEADS" \
  --trace_mode conflict \
  --position before_question \
  --metrics follow_conflict \
  --mask_scope all \
  --keep_mode self \
  --dtype bf16 \
  --out_json "ours_$R/ablate_selected_heads_all_hulumed4b_val_random.json" \
  --random_ablate \
  --random_seed 42 \
  --device cuda:1 > "ours_$R/ablate_random.log" 2>&1 &
p2=$!
rc=0; wait $p1 || rc=1; wait $p2 || rc=1
tail -5 "ours_$R/ablate_selected.log" "ours_$R/ablate_random.log"
save

step "eval_vqarad.sh"
python eval_vqarad_mm_support_conflict_use_wrong_csv.py \
  --data_csv ./data/nc_cc_both_correct_rerun_tmp.csv \
  --image_root . \
  --model "$MODEL" \
  --out_dir "ours_$R/eval" \
  --position before_question \
  --dtype auto \
  --device_map cuda:0 \
  --limit 0 || rc=1
save
step "done rc=$rc"
exit $rc
