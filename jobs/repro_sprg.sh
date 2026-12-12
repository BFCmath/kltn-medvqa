#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_DIR:?mount original-format InternVL3.5-8B and set MODEL_DIR}"
: "${MM_VISHAL_JSON:?mount the public MedHEval MM-VisHal.json}"
: "${SLAKE_IMAGES:?mount original SLAKE imgs with detection.json annotations}"
: "${VQARAD_IMAGES:?mount VQA-RAD image directory}"
: "${OUT_DIR:?}" "${WORK_DIR:?}" "${HF_HOME:?}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_DIR=$(cd "$MODEL_DIR" && pwd)
if [[ ! -f "$MODEL_DIR/config.json" || ! -f "$MODEL_DIR/modeling_internvl_chat.py" ]]; then
  echo "MODEL_DIR must contain the original InternVL3.5-8B weights and bundled Python code" >&2
  exit 2
fi
OUT="$OUT_DIR/sprg"
WORK="$WORK_DIR/repro_sprg"
mkdir -p "$OUT" "$WORK"
python "$ROOT/studies/repro/sprg/data.py" stage "$MM_VISHAL_JSON" "$WORK" "$OUT" \
  "$SLAKE_IMAGES" "$VQARAD_IMAGES" "${VQARAD_DETECTIONS:-}"

PIN=8262fbcf7f7573df491afe27257caadaf48c2d3a
UPSTREAM="$WORK/SPRG-$PIN"
if [[ -n "${SPRG_SOURCE:-}" ]]; then
  UPSTREAM="$SPRG_SOURCE"
  [[ "$(git -C "$UPSTREAM" rev-parse HEAD)" == "$PIN" ]]
else
  if [[ ! -d "$UPSTREAM/.git" ]]; then git init -q "$UPSTREAM"; fi
  if [[ "$(git -C "$UPSTREAM" rev-parse HEAD 2>/dev/null || true)" != "$PIN" ]]; then
    git -C "$UPSTREAM" fetch --depth 1 https://github.com/Henry991115/SPRG "$PIN"
    git -C "$UPSTREAM" checkout --detach "$PIN"
  fi
fi
if ! python -c 'import shortuuid, timm, einops, sentencepiece'; then
  pip_args=()
  if [[ -n "${WHEELS_DIR:-}" ]]; then
    pip_args=(--no-index --find-links "$WHEELS_DIR")
  fi
  python -m pip install "${pip_args[@]}" shortuuid timm einops sentencepiece
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EVAL="$UPSTREAM/internvl3.5-8b/eval"
python "$EVAL/model_vqa_med.py" --model-path "$MODEL_DIR" --device cuda \
  --question-file "$WORK/questions.json" --image-folder "$WORK/images" --answers-file "$OUT/original.jsonl"
python "$EVAL/model_vqa_med_with_detection.py" --model-path "$MODEL_DIR" --device cuda \
  --question-file "$WORK/questions.json" --image-folder "$WORK/images" --answers-file "$OUT/text.jsonl"
python "$ROOT/studies/repro/sprg/data.py" score "$WORK/questions.json" "$OUT"
