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
# fp16 by default: T4 has no native bf16 (bf16 ran ~10-12 s/item). The progress lines report empty outputs.
DTYPE=${DTYPE:-float16}
OUT="$OUT_DIR/$BENCH-$MODEL_VARIATION"
common=(--bench "$BENCH" --data-root "$DATA_ROOT" --model-dir "$MODEL_DIR" --methods "$METHODS"
        --limit "$LIMIT" --calib "$CALIB" $THINK --out "$OUT")
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
if [[ "${NGPU:-0}" -ge 2 && "${PARALLEL:-1}" == 1 ]]; then
  # One model copy per T4, each on half of the case groups; merged at the end.
  pids=()
  for g in 0 1; do
    ( CUDA_VISIBLE_DEVICES=$g python -m studies.competitor_sweep.run "${common[@]}" --dtype "$DTYPE" \
        --deadline-min "${DEADLINE_MIN:-650}" --shard "$g/2" 2>&1 | sed -u "s/^/[gpu$g] /"
      exit "${PIPESTATUS[0]}" ) &
    pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  python -m studies.competitor_sweep.run "${common[@]}" --merge
  exit $rc
fi
python -m studies.competitor_sweep.run "${common[@]}" --dtype "$DTYPE" --deadline-min "${DEADLINE_MIN:-650}"
