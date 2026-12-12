#!/usr/bin/env bash
# Competitor sweep on one benchmark. Env (set via make_kernel.py --env):
#   BENCH       medr2 | medvigil | echobench | craft_cue
#   DATA_MARKER file that marks the staged benchmark root under /kaggle/input (default manifest.jsonl)
#   DATA_SLUG   substring of the mounted path to prefer (e.g. kltn-stage-medvigil)
#   MODEL_VARIATION  Kaggle model variation, e.g. 4b-instruct | 4b-thinking
#   METHODS     comma list (default: all sweep competitors)
#   LIMIT       number of cases (0 = all); CALIB  calibration items (default 80)
#   DEADLINE_MIN  stop cleanly after this many minutes (default 650; Kaggle kills at 720)
set -euo pipefail
: "${BENCH:?set BENCH}"
MODEL_VARIATION=${MODEL_VARIATION:-4b-instruct}
METHODS=${METHODS:-vanilla,viper,trust_image,cot,craft,hdas,vcd,vcd_pccd,sprg}
LIMIT=${LIMIT:-0}
CALIB=${CALIB:-80}
THINK=""; [[ "$MODEL_VARIATION" == *thinking* ]] && THINK="--thinking"
if [[ "$BENCH" == craft_cue ]]; then
  DATA_ROOT=/kaggle/input   # adapter finds vqa_rad_closed_all.csv and Slake1.0/{train,test}.json itself
else
  DATA_ROOT=$(python -c "from medvqa.paths import find_dataset_dir as f; print(f('${DATA_SLUG:-}', '${DATA_MARKER:-manifest.jsonl}'))")
fi
MODEL_DIR=$(python -c "from medvqa.paths import find_model_dir as f; print(f('$MODEL_VARIATION'))")
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -m studies.competitor_sweep.run --bench "$BENCH" --data-root "$DATA_ROOT" --model-dir "$MODEL_DIR" \
  --methods "$METHODS" --limit "$LIMIT" --calib "$CALIB" $THINK --deadline-min "${DEADLINE_MIN:-650}" \
  --out "$OUT_DIR/$BENCH-$MODEL_VARIATION"
