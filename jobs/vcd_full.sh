#!/usr/bin/env bash
# VCD reproduction with the authors' code (github.com/DAMO-NLP-SG/VCD @ d6568ff, Apache-2.0, cloned at run time):
# LLaVA-1.5-7B, POPE MSCOCO (paper Table 1: random Regular 83.29 / VCD 87.73 accuracy, 5-run mean).
# Their launcher experiments/cd_scripts/llava1.5_pope.bash runs eval/object_hallucination_vqa_llava.py with
# --use_cd --cd_alpha 1 --cd_beta 0.2 --noise_step 500 --seed 55; the paper's appendix gives cd_beta 0.1 and
# noise_step 999 for POPE. Both are run (paper values first). Regular = same script without --use_cd.
# Seeds: the paper's 5 seeds are not given; we use 55 (script default) and 56-59.
# Environment: the pinned venv staged by jobs/stage_vcd.sh (torch 2.0.1, transformers 4.31.0), unpacked to /tmp/vcd.
# Resumable: one step per (setting, seed, mode); finished answer files in STATE (/kaggle/working/vcd) are skipped.
set -euo pipefail
: "${OUT_DIR:?}"
STATE=/kaggle/working/vcd; mkdir -p "$STATE"
prev=$(find /kaggle/input -path '*/vcd/STEPS' -type f 2>/dev/null | head -1 || true)
if [[ -n "$prev" && ! -f "$STATE/STEPS" ]]; then cp -r "$(dirname "$prev")/." "$STATE/"; chmod -R u+w "$STATE"; fi
touch "$STATE/STEPS"
ENV_TAR=$(find /kaggle/input -name vcd_env.tar.gz | head -1)
COCO=$(find /kaggle/input -type d -name coco_val2014 | head -1)
LLAVA=$(dirname "$(find /kaggle/input -path '*llava-v1.5-7b*' -name config.json | head -1)")
[[ -f "$ENV_TAR" && -d "$COCO" && -f "$LLAVA/config.json" ]]
[[ -x /tmp/vcd/env/bin/python ]] || tar -C / -xzf "$ENV_TAR"
# Their requirements.txt pins torch 2.0.1 but not numpy; numpy 2.x breaks torch 2.0 ("Could not infer dtype of
# numpy.float32"), so keep numpy 1.x (what torch 2.0.1 was built against).
/tmp/vcd/env/bin/python -c "import numpy,sys;sys.exit(int(numpy.__version__.split('.')[0])>=2)" \
  || { command -v uv >/dev/null || pip install -q uv; uv pip install --python /tmp/vcd/env/bin/python -q "numpy<2"; }
/tmp/vcd/env/bin/python -c "import numpy; print('VCD env numpy', numpy.__version__)"
PY=/tmp/vcd/env/bin/python
# transformers 4.31 / its huggingface_hub read TRANSFORMERS_CACHE / HUGGINGFACE_HUB_CACHE, not HF_HUB_CACHE,
# and the runner sets HF_HOME elsewhere: point all of them at the staged CLIP cache.
export HF_HOME=/tmp/vcd/hf HF_HUB_CACHE=/tmp/vcd/hf/hub HUGGINGFACE_HUB_CACHE=/tmp/vcd/hf/hub TRANSFORMERS_CACHE=/tmp/vcd/hf/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
FAILED=0
$PY -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.device_count())" | tee "$STATE/env.txt"

W=${WORK_DIR:-/tmp}; R=$W/VCD
[[ -d $R ]] || { git clone -q https://github.com/DAMO-NLP-SG/VCD "$R"; git -C "$R" checkout -q d6568ff; }
cd "$R/experiments"
mkdir -p checkpoints data/coco output
# Path-only change: LLaVA's config names the vision tower "openai/clip-vit-large-patch14-336" (an HF id);
# point it at the staged local snapshot so loading never needs the Hub cache lookup.
CLIP=$(dirname "$(find /tmp/vcd/hf -path '*clip-vit-large-patch14-336*' -name config.json | head -1)")
[[ -f "$CLIP/config.json" && -f "$CLIP/pytorch_model.bin" ]] || { echo "CLIP snapshot missing under /tmp/vcd/hf:"; find /tmp/vcd/hf -maxdepth 6 | head -20; exit 1; }
L2=${WORK_DIR:-/tmp}/llava-v1.5-7b; mkdir -p "$L2"; for f in "$LLAVA"/*; do ln -sfn "$f" "$L2/"; done
rm -f "$L2/config.json"
$PY -c "import json,sys;d=json.load(open(sys.argv[1]));d['mm_vision_tower']=sys.argv[3];json.dump(d,open(sys.argv[2],'w'),indent=2)" "$LLAVA/config.json" "$L2/config.json" "$CLIP"
echo "vision tower -> $CLIP"
LLAVA=$L2
ln -sfn "$LLAVA" checkpoints/llava-v1.5-7b; ln -sfn "$COCO" data/coco/val2014

run() {  # name, type, seed, then extra flags
  local n=$1 type=$2 seed=$3; shift 3
  grep -qx "$n" "$STATE/STEPS" && { echo "skip $n"; return 0; }
  [[ -z "${VCD_STEPS:-}" || " $VCD_STEPS " == *" $n "* ]] || { echo "not in VCD_STEPS: $n"; return 0; }
  echo "[$(date +%H:%M:%S)] $n"; local t=$(date +%s)
  if $PY ./eval/object_hallucination_vqa_llava.py --model-path ./checkpoints/llava-v1.5-7b \
       --question-file ./data/POPE/coco/coco_pope_${type}.json --image-folder ./data/coco/val2014 \
       --answers-file "$STATE/$n.jsonl" --seed "$seed" "$@" > "$STATE/$n.log" 2>&1 \
     && $PY ./eval/eval_pope.py --gt_files ./data/POPE/coco/coco_pope_${type}.json --gen_files "$STATE/$n.jsonl" \
       > "$STATE/$n.pope.txt" 2>&1; then
    echo "$n" >> "$STATE/STEPS"; printf '%s\tmin=%s\n' "$n" $(( ($(date +%s) - t) / 60 )) >> "$STATE/timings.tsv"
    tail -6 "$STATE/$n.pope.txt"
  else echo "$n FAILED"; tail -30 "$STATE/$n.log"; FAILED=$((FAILED + 1)); fi
  cp "$STATE/STEPS" "$STATE/timings.tsv" "$OUT_DIR/" 2>/dev/null || true
}
PAPER=(--use_cd --cd_alpha 1 --cd_beta 0.1 --noise_step 999)
SCRIPT=(--use_cd --cd_alpha 1 --cd_beta 0.2 --noise_step 500)
run random_s55_regular random 55
[[ -n "${VCD_STEPS:-}" ]] || grep -qx random_s55_regular "$STATE/STEPS" || { echo "first step failed: stopping"; exit 1; }
run random_s55_vcd     random 55 "${PAPER[@]}"
run random_s55_vcd_scriptdefaults random 55 "${SCRIPT[@]}"
for s in 56 57 58 59; do run random_s${s}_regular random $s; run random_s${s}_vcd random $s "${PAPER[@]}"; done
for type in popular adversarial; do
  for s in ${VCD_EXTRA_SEEDS:-55}; do run ${type}_s${s}_regular $type $s; run ${type}_s${s}_vcd $type $s "${PAPER[@]}"; done
done
echo "done: $(tr '\n' ' ' < "$STATE/STEPS")"
(( FAILED == 0 )) || { echo "$FAILED steps FAILED"; exit 1; }
