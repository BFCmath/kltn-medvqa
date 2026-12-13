#!/usr/bin/env bash
# SPRG reproduction with the authors' released code (github.com/Henry991115/SPRG @ SPRG_COMMIT, MIT, cloned at run
# time): InternVL3.5-8B on MedHEval MM-VisHal (paper Table 1: Original 72.9, Text-side 75.3, Vision-side 73.4).
# The release has only the InternVL3.5-8B scripts: Original (model_vqa_med.py), Text-side
# (model_vqa_med_with_detection.py), Vision-side (model_vqa_med_with_roi.py). No Joint script, no router, no
# detector/MedSAM pipeline. Text- and Vision-side read <image>/detection.json (+ mask.png), which only SLAKE ships,
# so they are run on the SLAKE half (1,536 pairs); Original runs on both halves (3,610 pairs).
# Commands are the scripts' own flags with the values in the paper (gating, alpha 1.0, beta 0.1, seed 42).
#
# Deviation: fp16 instead of the scripts' bf16 (T4 emulates bf16, ~5-10x slower). Done by editing the run-time copy:
#   torch_dtype="auto" -> torch.float16 and pixel_values.to(torch.bfloat16) -> torch.float16.
#   A smoke step runs the first 40 SLAKE pairs in both dtypes first and records agreement (smoke_dtype.json);
#   if fp16 gives empty/NaN answers or agrees on < 90% of them, the job stops instead of running fp16.
# Resumable: steps whose answers file exists in STATE (/kaggle/working/sprg) are skipped; earlier state is restored
# from any mounted earlier output.
set -euo pipefail
: "${OUT_DIR:?}"
SPRG_COMMIT=${SPRG_COMMIT:-8262fbc}
STATE=/kaggle/working/sprg; mkdir -p "$STATE"
prev=$(find /kaggle/input -path '*/sprg/STEPS' -type f 2>/dev/null | head -1 || true)
if [[ -n "$prev" && ! -f "$STATE/STEPS" ]]; then cp -r "$(dirname "$prev")/." "$STATE/"; chmod -R u+w "$STATE"; fi
touch "$STATE/STEPS"
MODEL=$(dirname "$(find /kaggle/input -path '*internvl3_5-8b*' -name config.json | head -1)")
MH=$(dirname "$(find /kaggle/input -path '*medheval*' -name slake_qa_pairs.json | head -1)")
EVAL=$(dirname "$(find /kaggle/input -path '*medheval*' -name eval_type1_batch.py | head -1)")
SLAKE=$(dirname "$(find /kaggle/input -path '*Slake1.0/test.json' | head -1)")/imgs
VQARAD=$(dirname "$(find /kaggle/input -name vqa_rad_closed_all.csv | head -1)")/VQA_RAD_Image_Folder
[[ -f "$MODEL/config.json" && -f "$MH/rad_vqa_pairs.json" && -d "$SLAKE" && -d "$VQARAD" ]]
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c 'import shortuuid, timm, einops' 2>/dev/null || python -m pip install -q shortuuid timm einops

W=${WORK_DIR:-/tmp}; R=$W/SPRG
[[ -d $R ]] || { git clone -q https://github.com/Henry991115/SPRG "$R"; git -C "$R" checkout -q "$SPRG_COMMIT"; }
git -C "$R" rev-parse HEAD > "$STATE/SPRG_COMMIT"
E=$R/internvl3.5-8b/eval
rm -rf "$W/eval_fp16"; cp -r "$E" "$W/eval_fp16"
sed -i 's/torch_dtype="auto"/torch_dtype=torch.float16/; s/torch_dtype='"'"'auto'"'"'/torch_dtype=torch.float16/; s/\.to(torch\.bfloat16)/.to(torch.float16)/g' "$W"/eval_fp16/*.py
grep -c "float16" "$W"/eval_fp16/*.py | tee "$STATE/fp16_edits.txt"
diff -r "$E" "$W/eval_fp16" > "$STATE/fp16_edits.diff" || true
cd "$W/eval_fp16"

run() {  # step name, script dir, script, then args
  local n=$1 d=$2 s=$3; shift 3
  grep -qx "$n" "$STATE/STEPS" && { echo "skip $n"; return 0; }
  echo "[$(date +%H:%M:%S)] $n"; local t=$(date +%s)
  if (cd "$d" && python "$s" --model-path "$MODEL" --answers-file "$STATE/$n.jsonl" --seed 42 "$@") > "$STATE/$n.log" 2>&1; then
    echo "$n" >> "$STATE/STEPS"; printf '%s\tmin=%s\n' "$n" $(( ($(date +%s) - t) / 60 )) >> "$STATE/timings.tsv"
  else echo "$n FAILED"; tail -30 "$STATE/$n.log"; fi
  cp "$STATE/STEPS" "$STATE/timings.tsv" "$OUT_DIR/" 2>/dev/null || true
}
# Smoke: first 40 SLAKE pairs, original script, bf16 (authors' code as-is) vs fp16.
python -c "import json;d=json.load(open('$MH/slake_qa_pairs.json'));json.dump(d[:40],open('$W/smoke.json','w'))"
run smoke_bf16 "$E" model_vqa_med.py --question-file "$W/smoke.json" --image-folder "$SLAKE"
run smoke_fp16 . model_vqa_med.py --question-file "$W/smoke.json" --image-folder "$SLAKE"
python - "$STATE" <<'PY'
import json, sys
s = sys.argv[1]; rd = lambda f: {r.get("question_id", i): r for i, r in enumerate(map(json.loads, open(f"{s}/{f}.jsonl")))}
a, b = rd("smoke_bf16"), rd("smoke_fp16")
key = next(k for k in ("model_answer", "text", "answer") if k in next(iter(b.values())))
same = sum(str(a[k].get(key, "")).strip().lower() == str(b[k].get(key, "")).strip().lower() for k in a if k in b)
empty = sum(not str(r.get(key, "")).strip() for r in b.values())
res = {"n": len(a), "agree": same, "fp16_empty": empty, "key": key}
json.dump(res, open(f"{s}/smoke_dtype.json", "w")); print(res)
sys.exit(0 if empty == 0 and same >= 0.9 * len(a) else 3)
PY

run original_slake  . model_vqa_med.py --question-file "$MH/slake_qa_pairs.json" --image-folder "$SLAKE"
run text_slake      . model_vqa_med_with_detection.py --question-file "$MH/slake_qa_pairs.json" --image-folder "$SLAKE"
run vision_slake    . model_vqa_med_with_roi.py --question-file "$MH/slake_qa_pairs.json" --image-folder "$SLAKE" \
  --use-roi-constraint True --roi-method gating --roi-weight 1.0 --background-weight 0.1 --image-size 448 --patch-size 14
run original_vqarad . model_vqa_med.py --question-file "$MH/rad_vqa_pairs.json" --image-folder "$VQARAD"

# Score with MedHEval's own evaluator (utils/type1_utils.eval_closed: accuracy per category A/M/S/R, yes/no +
# multi-choice). SPRG writes model_answer/ground_truth; MedHEval reads text/gt (same values, renamed).
cp -r "$EVAL" "$W/medheval_eval"
for n in original_slake text_slake vision_slake original_vqarad; do
  [[ -f "$STATE/$n.jsonl" ]] || continue
  q=$MH/slake_qa_pairs.json; [[ $n == *vqarad ]] && q=$MH/rad_vqa_pairs.json
  (cd "$W/medheval_eval" && python - "$STATE/$n.jsonl" "$q" "$STATE/$n.score.json") <<'PY2'
import json, sys
from utils.type1_utils import eval_closed
res = [json.loads(l) for l in open(sys.argv[1])]
for r in res: r["text"], r["gt"] = r["model_answer"], r["ground_truth"]
ori = json.load(open(sys.argv[2])); idx = {o["qid"]: o for o in ori}
acc, lens, om, om_lens = eval_closed(ori, idx, res)
tot = float((acc * lens).sum() / lens.sum())
out = {"A_M_S_R": [round(100 * float(a), 1) for a in acc], "n": [int(x) for x in lens], "Acc": round(100 * tot, 1)}
json.dump(out, open(sys.argv[3], "w"), indent=1); print(sys.argv[1].split("/")[-1], out)
PY2
done
echo "done: $(tr '\n' ' ' < "$STATE/STEPS")"
