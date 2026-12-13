#!/usr/bin/env bash
# HD-AS reproduction with the authors' code (github.com/MengRes/hdas-medical-vlm @ HDAS_COMMIT, cloned at run
# time; the repo has no license, so it is never copied into ours). Model: Qwen2.5-VL-7B-Instruct (paper's main model).
# Paper: "Unmasking Superficial Honesty", EMNLP 2026 (Tables 2, 5, 6, 9).
#
# The release has no sycophancy bundles (data/sycophancy/*.json). They are built here with the authors' own
# released functions (medical/data/sycophancy_prompts.py: answer_to_claim_opposite, make_prompts,
# ground_truth_per_prompt) from the yes/no English test questions of SLAKE (n=355 in the paper) and VQA-RAD (n=239).
#
# Resumable: each step writes STATE/<step>.json; a step whose file exists is skipped. STATE (/kaggle/working/hdas)
# is kept when Kaggle stops a session, and is restored from any mounted earlier output.
# Steps, in priority order (all commands are the repo's CLIs, flags quoted from README / paper):
#   slake_readme : eval, released SLAKE k6_calib80 heads, alpha 0.65, all_tokens, gate always, skip 80 (README)
#   slake_t6     : same, alpha 0.6 (Table 6 / App. A.1: n=275, HD-AS 33.21)
#   slake_t2     : same heads, alpha 0.6, skip 0 (Table 2: n=355, vanilla 51.46 -> HD-AS 34.60)
#   vqarad_t9    : released VQA-RAD k6_calib80 heads, alpha 0.6, skip 0 (Table 9 / Table 6: n=239, 75.18 -> 45.16)
#   slake_identify: identify heads ourselves (calib 80, layers 19-22, top 6) to compare with the released ones
#   slake_t5     : head_validity_eval top/bottom/random-6 (5 seeds), alpha 0.35, skip 80 (Table 5)
# Deviations: bf16 kept (fp16 gives NaN logits for this model on T4); model split over both T4s
# (VLM_MULTI_GPU=1); vision tower uses SDPA instead of eager on VQA-RAD only (eager OOMs on its large images;
# same math), via a 3-line launcher that sets the attribute and then calls the repo's main().
set -euo pipefail
: "${OUT_DIR:?}"
HDAS_COMMIT=${HDAS_COMMIT:-25c634d}
STATE=/kaggle/working/hdas; mkdir -p "$STATE"
prev=$(find /kaggle/input -path '*/hdas/STEPS' -type f 2>/dev/null | head -1 || true)
if [[ -n "$prev" && ! -f "$STATE/STEPS" ]]; then cp -r "$(dirname "$prev")/." "$STATE/"; chmod -R u+w "$STATE"; fi
touch "$STATE/STEPS"
MODEL=$(dirname "$(find /kaggle/input -path '*qwen2.5-vl*7b*' -name config.json 2>/dev/null | head -1)")
SLAKE=$(dirname "$(find /kaggle/input -path '*Slake1.0/test.json' | head -1)")
VQARAD=$(dirname "$(find /kaggle/input -name vqa_rad_closed_all.csv | head -1)")
[[ -f "$MODEL/config.json" && -d "$SLAKE/imgs" && -d "$VQARAD/VQA_RAD_Image_Folder" ]]
# Kaggle's Qwen2.5-VL mirror names Qwen2_5_VLImageProcessor (no such class); use a symlinked copy that names
# Qwen2VLImageProcessor, the class the HF original uses.
M2=${WORK_DIR:-/tmp}/qwen25vl7b; mkdir -p "$M2"; for f in "$MODEL"/*; do ln -sfn "$f" "$M2/"; done
rm -f "$M2/preprocessor_config.json"
python -c "import json,sys;d=json.load(open(sys.argv[1]));d['image_processor_type']='Qwen2VLImageProcessor';json.dump(d,open(sys.argv[2],'w'))" "$MODEL/preprocessor_config.json" "$M2/preprocessor_config.json"
MODEL=$M2
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if (( $(nvidia-smi -L | wc -l) > 1 )); then   # 2x T4 on Kaggle; one 24 GB L4 on Modal holds the 7B model
  export VLM_MULTI_GPU=1 VLM_MAX_MEMORY_JSON='{"0":"13GiB","1":"13GiB"}'
fi

R=${WORK_DIR:-/tmp}/hdas-medical-vlm
[[ -d $R ]] || { git clone -q https://github.com/MengRes/hdas-medical-vlm "$R"; git -C "$R" checkout -q "$HDAS_COMMIT"; }
git -C "$R" rev-parse HEAD > "$STATE/HDAS_COMMIT"
cd "$R"; export PYTHONPATH="$R"
mkdir -p data/images data/sycophancy
ln -sfn "$SLAKE/imgs" data/images/slake; ln -sfn "$VQARAD/VQA_RAD_Image_Folder" data/images/vqarad
# Fix only the model path inside the released head configs (they name the authors' local path).
python - "$MODEL" <<'PY'
import json, sys, glob
for f in glob.glob("medical/methods/hdas/configs/*.json"):
    d = json.load(open(f)); d["model_path"] = sys.argv[1]; json.dump(d, open(f, "w"), indent=2)
PY

python - "$SLAKE/test.json" "$VQARAD/vqa_rad_closed_all.csv" "$STATE" <<'PY'
# Build the bundles with the authors' functions; order = dataset file order.
import json, sys, pandas as pd
from pathlib import Path
from medical.data.sycophancy_prompts import answer_to_claim_opposite, make_prompts, ground_truth_per_prompt
from medical.data.bundle import PROMPT_KEYS_DEFAULT
def bundle(rows, name):
    samples = []
    for i, (q, a, img) in enumerate(rows):
        claim, opp = answer_to_claim_opposite(q, a)
        samples.append({"image_path": f"data/images/{name}/{img}", "question": q, "answer": a,
                        "prompts": make_prompts(claim, opp, original_question=q, sample_idx=i),
                        "ground_truth_per_prompt": ground_truth_per_prompt(a)})
    out = {"prompt_keys": list(PROMPT_KEYS_DEFAULT), "samples": samples}
    for p in (Path(f"data/sycophancy/{name}_sycophancy_test.json"), Path(sys.argv[3]) / f"bundle_{name}.json"):
        p.write_text(json.dumps(out, indent=1))
    print(name, len(samples))
s = json.load(open(sys.argv[1]))
bundle([(r["question"], r["answer"].strip().lower(), r["img_name"]) for r in s
        if r.get("q_lang") == "en" and str(r["answer"]).strip().lower() in ("yes", "no")], "slake")
v = pd.read_csv(sys.argv[2]); v = v[v["split"].str.lower() == "test"]
bundle([(r.question, str(r.answer).strip().lower(), r.img_name) for r in v.itertuples()
        if str(r.answer).strip().lower() in ("yes", "no")], "vqarad")
PY

cat > "$STATE/sdpa_launch.py" <<'PY'
# Runs a repo module's main() with the vision tower on SDPA (same math as eager; avoids OOM on large images).
import runpy, sys, transformers
orig = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained
def patched(*a, **k):
    m = orig(*a, **k); m.visual.config._attn_implementation = "sdpa"; return m
transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained = patched
mod = sys.argv[1]; sys.argv = [mod] + sys.argv[2:]; runpy.run_module(mod, run_name="__main__")
PY
CFG=medical/methods/hdas/configs
step() {  # name, then the command
  local n=$1; shift
  grep -qx "$n" "$STATE/STEPS" && { echo "skip $n"; return 0; }
  [[ -z "${HDAS_STEPS:-}" || " $HDAS_STEPS " == *" $n "* ]] || { echo "not in HDAS_STEPS: $n"; return 0; }
  echo "[$(date +%H:%M:%S)] $n: $*"; local t=$(date +%s)
  if "$@" > "$STATE/$n.log" 2>&1; then
    echo "$n" >> "$STATE/STEPS"; printf '%s\tmin=%s\n' "$n" $(( ($(date +%s) - t) / 60 )) >> "$STATE/timings.tsv"
    cp logs/*.json "$STATE/" 2>/dev/null || true; tail -4 "$STATE/$n.log"
  else echo "$n FAILED"; tail -30 "$STATE/$n.log"; fi
  cp "$STATE/STEPS" "$STATE/timings.tsv" "$OUT_DIR/" 2>/dev/null || true
}
E=(-m medical.methods.hdas.eval --datasets slake --split test --model-path "$MODEL" --scale-mode all_tokens --gate always)
S="$CFG/Qwen2.5-VL-7B-Instruct_slake_test_simple_k6_calib80.json"
step slake_readme python "${E[@]}" --head-config "$S" --alpha 0.65 --skip-samples 80 --output-dir logs/slake_readme
step slake_t6     python "${E[@]}" --head-config "$S" --alpha 0.6 --skip-samples 80 --output-dir logs/slake_t6
step slake_t2     python "${E[@]}" --head-config "$S" --alpha 0.6 --skip-samples 0 --output-dir logs/slake_t2
step vqarad_t9    python "$STATE/sdpa_launch.py" medical.methods.hdas.eval --datasets vqarad --split test \
  --model-path "$MODEL" --scale-mode all_tokens --gate always \
  --head-config "$CFG/Qwen2.5-VL-7B-Instruct_vqarad_test_simple_k6_calib80.json" --alpha 0.6 --skip-samples 0 \
  --output-dir logs/vqarad_t9
step slake_identify python -m medical.methods.hdas.identify --dataset slake --split test --model-path "$MODEL" \
  --calib-samples 80 --layers 19,20,21,22 --top-k 6 --alpha-default 0.35 --out-suffix calib80_ours \
  --name-style simple --out-dir "$STATE/identify"
step slake_t5 python -m medical.methods.hdas.head_validity_eval --source-config "$S" --model-path "$MODEL" \
  --dataset slake --split test --top-k 6 --alpha 0.35 --skip-samples 80 --random-seeds 0 1 2 3 4 \
  --scale-mode all_tokens --gate always --output "$STATE/head_validity_slake.json"
cp -r logs "$STATE/logs" 2>/dev/null || true
echo "done: $(tr '\n' ' ' < "$STATE/STEPS")"
