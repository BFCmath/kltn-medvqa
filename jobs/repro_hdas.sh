#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_DIR:?mount Qwen2.5-VL-7B-Instruct and set MODEL_DIR}"
: "${SLAKE_TEST:?mount SLAKE test.json}" "${SLAKE_IMAGES:?mount the SLAKE imgs directory}"
: "${VQARAD_TEST:?mount VQA-RAD test annotations or the CRAFT CSV}" "${VQARAD_IMAGES:?mount the VQA-RAD image directory}"
: "${OUT_DIR:?}" "${WORK_DIR:?}" "${HF_HOME:?}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_DIR=$(cd "$MODEL_DIR" && pwd)
[[ -f "$MODEL_DIR/config.json" ]]
PIN=25c634d1169c11aa5fb657b4502b47b399afc1ff
UPSTREAM="$WORK_DIR/hdas-$PIN"
if [[ ! -d "$UPSTREAM/.git" ]]; then
  git init -q "$UPSTREAM"
fi
if [[ "$(git -C "$UPSTREAM" rev-parse HEAD 2>/dev/null || true)" != "$PIN" ]]; then
  git -C "$UPSTREAM" fetch --depth 1 https://github.com/MengRes/hdas-medical-vlm "$PIN"
  git -C "$UPSTREAM" checkout --detach "$PIN"
fi
OUT="$OUT_DIR/hdas"
mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLM_MULTI_GPU=1
if [[ -z "${VLM_MAX_MEMORY_JSON:-}" ]]; then
  export VLM_MAX_MEMORY_JSON='{"0":"13GiB","1":"13GiB"}'
fi
export PYTHONPATH="$UPSTREAM:${PYTHONPATH:-}"
for input in SLAKE_TEST SLAKE_IMAGES VQARAD_TEST VQARAD_IMAGES; do
  value=${!input}
  if [[ "$value" != /* ]]; then printf -v "$input" '%s/%s' "$PWD" "$value"; fi
done
cd "$UPSTREAM"
python "$ROOT/studies/repro/hdas/build_bundles.py" --slake-test "$SLAKE_TEST" --slake-images "$SLAKE_IMAGES" \
  --vqarad-test "$VQARAD_TEST" --vqarad-images "$VQARAD_IMAGES" | tee "$OUT/bundle_counts.txt"

run() { python "$ROOT/studies/repro/hdas/run_fp16.py" "$@"; }
slug=$(python -c 'import re, sys; print(re.sub(r"[^\w.\-]+", "_", sys.argv[1]))' "${MODEL_DIR##*/}")
# 1) Paper reproduction proper: full test splits with the authors' released head lists and the
#    paper's terminal-token intervention. Runs first so a calibration failure can't block it.
for dataset in slake vqarad; do
  run eval --model-path "$MODEL_DIR" --datasets "$dataset" --split test \
    --head-config "medical/methods/hdas/configs/Qwen2.5-VL-7B-Instruct_${dataset}_test_simple_k6_calib80.json" \
    --alpha 0.65 --scale-mode decision_only --gate always --skip-samples 0 \
    --output-dir "$OUT/${dataset}_full_frozen"
done

# 2) Re-identify heads ourselves (calib 80/40) and evaluate on the held-out rest. A failure here
#    (e.g. no flips -> "No scores") is logged and skipped.
for dataset in slake vqarad; do
  sizes=80
  if [[ "$dataset" == slake ]]; then sizes="80 40"; fi
  for n in $sizes; do
    dest="$OUT/${dataset}_calib${n}"
    mkdir -p "$dest"
    if ! run identify --model-path "$MODEL_DIR" --dataset "$dataset" --split test \
      --calib-samples "$n" --layers 19,20,21,22 --top-k 6 --alpha-default 0.65 \
      --name-style simple --out-dir "$dest" --out-suffix "calib$n"; then
      echo "identify failed for $dataset calib$n; skipping its eval" | tee -a "$OUT/failures.txt"
      continue
    fi
    run eval --model-path "$MODEL_DIR" --datasets "$dataset" --split test \
      --head-config "$dest/${slug}_${dataset}_test_simple_k6_calib${n}.json" --alpha 0.65 --scale-mode all_tokens --gate always \
      --skip-samples "$n" --output-dir "$dest"
  done
done
