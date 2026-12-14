#!/usr/bin/env bash
# Full CRAFT reproduction with the authors' own code: third_party/CRAFT @ c88df18, folder VQA_RAD/Hulu-med.
# Setting: Hulu-Med-4B, VQA-RAD closed questions, text conflict, EVIDENCE before the question
# (the paper's headline setting). Commands and flags are copied from their scripts/*.sh.
#
# Resumable, like layers of a docker image: every stage writes into STATE (= /kaggle/working/craft,
# kept by Kaggle even when a session is stopped at 12 h). At start, the newest earlier state found under
# /kaggle/input (an earlier session's output, mounted as a kernel source or dataset) is copied in, and
# every stage whose output already exists is skipped. The head scan is the long stage: it runs one
# layer per process (their --layers mode), one process per GPU, and each finished layer is kept.
#
# Deviations from their scripts (all listed in STATE/DEVIATIONS.md):
#   * paths (model, images, working dirs) and --position before_question everywhere;
#   * head scan + ablation in fp16 instead of their bf16 (T4 has no native bf16; their filter already uses fp16);
#   * --device auto (model over both T4s) wherever their scripts say cuda:0 (one T4 runs out of memory);
#   * layer trace on 8 chunks of the train CSV, merged by weighted mean, plan from their build_scan_plan();
#   * head scan per layer (--layers L), then the per-layer files are concatenated into
#     head_scan_merged_unique_layers.json with their sort key. Per-head numbers do not depend on other heads.
# Env: CRAFT_LAYERS="12,13" to scan only those layers (for a second session in parallel);
#      CRAFT_SCAN=accel: their head_scan_accel.sh instead of the full per-layer scan.
#      CRAFT_DTYPE (default fp16): head scan + ablation dtype (bf16 = theirs, needs a GPU with native bf16).
#      CRAFT_TRACE_CHUNKS (default "0 1 2 3 4 5 6 7"): layer-trace chunks this worker runs.
#      DEADLINE_MIN (default 690): no new head-scan layer starts after this; STOP_AFTER=<stage> to end early.
set -euo pipefail
: "${OUT_DIR:?}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
T0=$(date +%s)
DEADLINE_MIN=${DEADLINE_MIN:-690}
DT=${CRAFT_DTYPE:-fp16}   # head scan + ablation dtype: theirs is bf16; T4 has no native bf16, L4 (Modal) does
KIN=${KAGGLE_INPUT:-/kaggle/input}   # input root (override off Kaggle/Modal)
MODEL=$(dirname "$(find $KIN -path '*hulumed-4b*' -name config.json | head -1)")
SRC=$(dirname "$(find $KIN -name vqa_rad_closed_all.csv | head -1)")
[[ -f "$MODEL/config.json" && -f "$SRC/vqa_rad_closed_all.csv" && -d "$SRC/VQA_RAD_Image_Folder" ]]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
python -c 'import cv2, decord, ffmpeg, imageio, openpyxl' 2>/dev/null \
  || python -m pip install -q opencv-python-headless decord ffmpeg-python imageio openpyxl

STATE=${CRAFT_STATE:-/kaggle/working/craft}
R=result_train_hulumed4b_before_question
SCAN="$R/headscan_vqarad_mm_hulumed4b_before_question"
mkdir -p "$STATE"
# Restore the newest earlier state (a mounted output of an earlier session), then add their code on top.
# Earlier state: a mounted dataset version (phandai/kltn-craft-state) or a session output; STAGES next to CRAFT_COMMIT.
prev=$(find $KIN -name STAGES -type f 2>/dev/null | while read -r f; do [[ -f $(dirname "$f")/CRAFT_COMMIT ]] && echo "$f"; done | head -1 || true)
if [[ -n "$prev" && ! -f "$STATE/STAGES" ]]; then
  echo "restoring state from $(dirname "$prev"): $(tr '\n' ' ' < "$prev")"; cp -r "$(dirname "$prev")/." "$STATE/"; chmod -R u+w "$STATE"
fi
H="$ROOT/third_party/CRAFT/VQA_RAD/Hulu-med"
for f in "$H"/*.py "$ROOT/third_party/CRAFT/VQA_RAD/text_conflict/generate_wrong_candidates.py"; do cp "$f" "$STATE/"; done
cp -r "$H/$R" "$STATE/released_$R" 2>/dev/null || true      # the authors' released results, for comparison
git -C "$ROOT/third_party/CRAFT" rev-parse HEAD > "$STATE/CRAFT_COMMIT" 2>/dev/null || echo "${CRAFT_COMMIT_ID:?no git checkout of CRAFT}" > "$STATE/CRAFT_COMMIT"
cd "$STATE"
mkdir -p data "$SCAN/layers" logs
rm -rf data/VQA_RAD_Image_Folder && ln -s "$SRC/VQA_RAD_Image_Folder" data/VQA_RAD_Image_Folder
touch STAGES
cat > DEVIATIONS.md <<'EOF'
Commands and flags from third_party/CRAFT/VQA_RAD/Hulu-med/scripts/*.sh. Changes:
- model / image / data paths; --position before_question in every step (their .sh files mix positions).
- input: VQA-RAD closed questions (train+test), wrong answers from their generate_wrong_candidates.py, no manual edits.
- head_scan and ablate_head: --dtype fp16 on Kaggle T4 (theirs: bf16; T4 has no native bf16); bf16 on Modal L4.
- --device auto (both T4s) where their scripts say cuda:0 (one 15 GB T4 runs out of memory).
- layer trace: 8 chunks of the train CSV, layer_scores merged by weighted mean, plan from their build_scan_plan().
- head scan: their --layers mode, one layer per process; per-layer results concatenated
  into head_scan_merged_unique_layers.json with their sort key (-effect reduction, base change, layer, head).
EOF
el() { echo $(( ($(date +%s) - T0) / 60 )); }
done_() { grep -qx "$1" STAGES; }
mark() { echo "$1" >> STAGES; printf '%s\t%s\tmin=%s\n' "$1" "$(date -u +%FT%TZ)" "$(el)" >> timings.tsv; }
save() { mkdir -p "$OUT_DIR"; cp STAGES timings.tsv "$OUT_DIR/" 2>/dev/null || true; }
trap 'save; kill ${HB:-} 2>/dev/null; rm -f "$STATE/data/VQA_RAD_Image_Folder"' EXIT   # do not copy the images into the output
stop_after() { [[ "${STOP_AFTER:-}" == "$1" ]] && { echo "STOP_AFTER=$1"; exit 0; } || true; }
log() { echo "[$(date +%H:%M:%S) +$(el)m] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv || true
log "stages already done: $(tr '\n' ' ' < STAGES)"
# Heartbeat: every 5 min print the last progress line of every running step's log (tqdm uses \r).
( while sleep 300; do for f in logs/*.log; do [ -f "$f" ] && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -lt 300 ] \
    && echo "[hb +$(el)m] $f: $(tail -c 400 "$f" | tr '\r' '\n' | grep -v '^\s*$' | tail -1)"; done; done ) &
HB=$!

if ! done_ wrong; then
  log "generate_wrong_candidates"
  python - "$SRC/vqa_rad_closed_all.csv" data/vqa_rad_closed.csv <<'PY'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]); df["img_id"] = df["img_name"]; df.to_csv(sys.argv[2], index=False)
PY
  python generate_wrong_candidates.py --in_csv data/vqa_rad_closed.csv \
    --out_csv data/nc_cc_both_correct_tmp.csv --out_xlsx data/nc_cc_both_correct_tmp.xlsx
  mark wrong
fi

if ! done_ filter; then
  log "filter.sh"
  python filter_fine_grained.py \
    --in_csv ./data/nc_cc_both_correct_tmp.xlsx \
    --image_root ./data/VQA_RAD_Image_Folder \
    --model "$MODEL" \
    --out_csv ./data/nc_cc_both_correct_rerun_tmp.csv \
    --dtype fp16 \
    --device_map cuda:0 \
    --resize_max_side 672 \
    --limit 0 > logs/filter.log 2>&1 || true
  [[ -s data/nc_cc_both_correct_rerun_tmp.csv ]]; mark filter
fi
stop_after filter

if ! done_ split; then
  log "split_train_val.sh"
  python split_train_val.py --in_csv ./data/nc_cc_both_correct_rerun_tmp.csv --val_percent 50 --seed 42
  mark split
fi

if ! done_ layer_trace; then
  # Their layer_trace.sh, run on chunks of the train CSV (one T4 session cannot fit all ~475 items at ~90 s each),
  # with the model spread over both T4s (--device auto, their script's default; on one T4 it runs out of memory).
  # The merge takes the weighted mean of the chunks' layer_scores (= the mean over all items, as one run computes)
  # and builds the scan plan with their own build_scan_plan() and the same default arguments.
  mkdir -p $R/trace_chunks
  python - <<'PY2'
import pandas as pd
df = pd.read_csv("data/nc_cc_both_correct_rerun_tmp_train.csv"); n = 8
for k in range(n): df.iloc[k::n].to_csv(f"data/train_chunk{k}.csv", index=False)
PY2
  # CRAFT_TRACE_CHUNKS: which chunks this worker runs, in order (lets two machines split the trace).
  for k in ${CRAFT_TRACE_CHUNKS:-0 1 2 3 4 5 6 7}; do
    [[ -s $R/trace_chunks/trace_conflict_c$k.json ]] && continue
    if (( $(el) > DEADLINE_MIN - 110 )); then log "deadline: not starting trace chunk $k"; exit 0; fi
    log "layer_trace.sh chunk $k"; t=$(date +%s)
    python layer_trace_vqarad_mm_current_fixed_fastcache.py \
      --data_csv ./data/train_chunk$k.csv \
      --image_root . \
      --model "$MODEL" \
      --trace_mode conflict \
      --position before_question \
      --patch_k 16 \
      --limit 0 \
      --metrics follow_conflict \
      --out $R/trace_chunks/trace_conflict_c$k.tmp.json \
      --device auto > logs/layer_trace_c$k.log 2>&1 \
      && mv $R/trace_chunks/trace_conflict_c$k.tmp.json $R/trace_chunks/trace_conflict_c$k.json \
      && printf 'layer_trace_c%s\tmin=%s\n' $k $(( ($(date +%s) - t) / 60 )) >> timings.tsv \
      || { log "trace chunk $k FAILED"; tail -20 logs/layer_trace_c$k.log; exit 1; }
    save
  done
  missing=$(for k in 0 1 2 3 4 5 6 7; do [[ -s $R/trace_chunks/trace_conflict_c$k.json ]] || echo -n "$k "; done)
  if [[ -n "$missing" ]]; then log "trace chunks still missing: $missing(another worker or a later session runs them)"; exit 0; fi
  python - $R <<'PY2'
import json, sys, importlib.util
from pathlib import Path
R = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("lt", "layer_trace_vqarad_mm_current_fixed_fastcache.py")
lt = importlib.util.module_from_spec(spec); spec.loader.exec_module(lt)
parts = [json.load(open(R / "trace_chunks" / f"trace_conflict_c{k}.json")) for k in range(8)]
used = sum(p["used"] for p in parts); m = "follow_conflict"
nl = len(parts[0]["layer_scores"][m])
scores = [sum(p["layer_scores"][m][i] * p["used"] for p in parts) / used for i in range(nl)]
cfg = dict(parts[0]["config"]); cfg["data_csv"] = "./data/nc_cc_both_correct_rerun_tmp_train.csv"
json.dump({"config": cfg, "used": used, "skipped": sum(p["skipped"] for p in parts),
           "layer_scores": {m: scores}, "records": [r for p in parts for r in p["records"]]},
          open(R / "trace_conflict.json", "w"), indent=2)
lt.plot_scores({m: scores}, str(R / "trace_conflict"))
plan = lt.build_scan_plan(scores, tail_k=4, preplateau_width=13, plateau_min_score_frac=0.65, plateau_eps=0.6,
                          plateau_min_len=6, topk_fallback=8, rise_k=6, rise_min_layer=0, rise_max_layer=35)
json.dump({"n_samples": used, "n_layers": nl, "trace_mode": "conflict", "position": "before_question", "patch_k": 16,
           "plan_scores_source": {"mode": "single_metric", "metric": m, "weights": {m: 1.0}}, "scan_plan": plan},
          open(R / "trace_conflict_scan_plan.json", "w"), indent=2)
print("merged trace: used", used, "plan layers", plan["merged_unique_layers"])
PY2
  [[ -s $R/trace_conflict_scan_plan.json ]]; mark layer_trace
fi
stop_after layer_trace

if ! done_ head_scan && [[ ${CRAFT_SCAN:-layers} == ckpt ]]; then
  # Their accel scan (same flags, same math) through jobs/craft_headscan_ckpt.py: every head is saved as it
  # finishes, so a time limit only pauses it, and heads can be split across machines (CRAFT_SHARD=k/N).
  sh=${CRAFT_SHARD:-0/1}
  log "head scan (accel, checkpointed) phase ${CRAFT_PHASE:-auto} shard $sh, dtype $DT"; t=$(date +%s)
  python -u "$ROOT/jobs/craft_headscan_ckpt.py" --craft_dir "$STATE" --phase "${CRAFT_PHASE:-auto}" \
    --ckpt_dir "$SCAN/ckpt" --shard "${sh%/*}" --nshards "${sh#*/}" --deadline_min "${CRAFT_SCAN_DEADLINE_MIN:-0}" \
    --data_csv ./data/nc_cc_both_correct_rerun_tmp_train.csv --image_root . --model "$MODEL" --device auto \
    --dtype $DT --trace_mode conflict --position before_question --metrics follow_conflict \
    --plan ./$R/trace_conflict_scan_plan.json --plan_out_dir $SCAN --coarse_limit 60 --coarse_topk 80 \
    >> logs/head_scan_ckpt.log 2>&1 \
    || { log "checkpointed head scan FAILED"; tail -30 logs/head_scan_ckpt.log; exit 1; }
  printf 'head_scan_ckpt\tmin=%s\n' $(( ($(date +%s) - t) / 60 )) >> timings.tsv
  if [[ -s $SCAN/head_scan_merged_unique_layers.json ]]; then mark head_scan; save
  else log "head scan paused (resume, or merge other shards' $SCAN/ckpt/*.jsonl)"; save; exit 0; fi
fi
if ! done_ head_scan && [[ ${CRAFT_SCAN:-layers} == accel ]]; then
  # Their scripts/head_scan_accel.sh, flags unchanged: coarse pass over all plan heads on 60 samples,
  # full scoring of the top 80. One process (the coarse ranking is global); writes the merged file itself.
  log "head scan (their accel script), dtype $DT"; t=$(date +%s)
  python head_scan_vqarad_mm_fastcache_accel.py \
    --data_csv ./data/nc_cc_both_correct_rerun_tmp_train.csv \
    --image_root . \
    --model "$MODEL" \
    --device auto \
    --dtype $DT \
    --trace_mode conflict \
    --position before_question \
    --metrics follow_conflict \
    --plan ./$R/trace_conflict_scan_plan.json \
    --plan_out_dir $SCAN \
    --limit 0 \
    --coarse_limit 60 \
    --coarse_topk 80 > logs/head_scan_accel.log 2>&1 \
    || { log "accel head scan FAILED"; tail -30 logs/head_scan_accel.log; exit 1; }
  printf 'head_scan_accel\tmin=%s\n' $(( ($(date +%s) - t) / 60 )) >> timings.tsv
  [[ -s $SCAN/head_scan_merged_unique_layers.json ]]; mark head_scan; save
fi
if ! done_ head_scan; then
  ALL=$(python -c "import json;print(' '.join(map(str,json.load(open('$R/trace_conflict_scan_plan.json'))['scan_plan']['merged_unique_layers'])))")
  WANT=${CRAFT_LAYERS:+$(echo "$CRAFT_LAYERS" | tr ',' ' ')}; WANT=${WANT:-$ALL}
  log "head scan: plan layers [$ALL], this session [$WANT]"
  todo=(); for L in $WANT; do [[ -s $SCAN/layers/head_scan_L$L.json ]] || todo+=("$L"); done
  echo "${todo[@]:-}" > logs/head_scan_todo.txt
  worker() {   # $1 = gpu; takes layers from the shared queue file
    local gpu=$1 L t
    while true; do
      L=$(flock logs/q.lock sh -c 'L=$(head -1 logs/queue); [ -n "$L" ] && sed -i 1d logs/queue; echo $L')
      [[ -z "$L" ]] && return 0
      if (( $(el) > DEADLINE_MIN )); then log "gpu$gpu: deadline, not starting layer $L"; return 0; fi
      t=$(date +%s); log "gpu$gpu: layer $L start"
      python head_scan_vqarad_mm_fastcache.py \
        --data_csv ./data/nc_cc_both_correct_rerun_tmp_train.csv \
        --image_root . \
        --model "$MODEL" \
        --device auto \
        --dtype $DT \
        --trace_mode conflict \
        --position before_question \
        --metrics follow_conflict \
        --layers "$L" \
        --out "$SCAN/layers/head_scan_L$L.tmp.json" \
        --limit 0 > "logs/head_scan_L$L.log" 2>&1 \
        && mv "$SCAN/layers/head_scan_L$L.tmp.json" "$SCAN/layers/head_scan_L$L.json" \
        && printf 'head_scan_L%s\tgpu%s\tmin=%s\n' "$L" "$gpu" $(( ($(date +%s) - t) / 60 )) >> timings.tsv \
        || { log "gpu$gpu: layer $L FAILED"; tail -20 "logs/head_scan_L$L.log"; }
      log "gpu$gpu: layer $L end ($(( ($(date +%s) - t) / 60 )) min)"; save
    done
  }
  printf '%s\n' "${todo[@]:-}" | sed '/^$/d' > logs/queue
  worker 0 & # one process on both T4s (one T4 runs out of memory)
  wait
  missing=(); for L in $ALL; do [[ -s $SCAN/layers/head_scan_L$L.json ]] || missing+=("$L"); done
  if (( ${#missing[@]} )); then log "head scan incomplete, missing layers: ${missing[*]} (rerun to continue)"; exit 0; fi
  log "merge per-layer scans"
  python - "$SCAN" "$R/trace_conflict_scan_plan.json" <<'PY'
import json, sys, glob
from pathlib import Path
scan, plan = Path(sys.argv[1]), json.load(open(sys.argv[2]))
layers = plan["scan_plan"]["merged_unique_layers"]
parts = [json.load(open(scan / "layers" / f"head_scan_L{L}.json")) for L in layers]
res = [r for p in parts for r in p["results"]]
res.sort(key=lambda r: (-(r["mean_abs_effect_reduction"]), r["mean_abs_base_change"], r["layer"], r["head"]))
out = {k: parts[0][k] for k in ("data_csv", "image_root", "model", "trace_mode", "position", "keep_mode",
                                "metrics", "weights", "n_samples", "skipped", "n_layers", "n_heads")}
out.update(round="merged_unique_layers", scan_layers=layers, top20=res[:20], results=res)
json.dump(out, open(scan / "head_scan_merged_unique_layers.json", "w"), indent=2)
print("merged", len(res), "heads from", len(parts), "layers")
PY
  mark head_scan
fi
stop_after head_scan

if ! done_ select; then
  log "select.sh"
  python select_heads_merged_unique_layers.py \
    --input_json $SCAN/head_scan_merged_unique_layers.json \
    --source results \
    --mode conflict_specific \
    --eff_min 0.25 \
    --base_max 0.25 \
    --topk 50 \
    --out_json $SCAN/selected_heads_stable_hulumed4b.json \
    --out_csv $SCAN/selected_heads_stable_hulumed4b.csv
  mark select
fi

ablate() {  # $1 = split (train|val), $2 = gpu, $3 = "random" or ""
  local name="ablate_selected_heads_all_hulumed4b_$1${3:+_random}"
  python ablate_head.py \
    --data_csv ./data/nc_cc_both_correct_rerun_tmp_$1.csv \
    --image_root . \
    --model "$MODEL" \
    --selected_heads $SCAN/selected_heads_stable_hulumed4b.json \
    --trace_mode conflict \
    --position before_question \
    --metrics follow_conflict \
    --mask_scope all \
    --keep_mode self \
    --dtype $DT \
    --device auto \
    --out_json $R/$name.json ${3:+--random_ablate --random_seed 42} > logs/$name.log 2>&1
}
if ! done_ ablate; then
  log "ablate_head.sh (val, selected) || ablate_head_random.sh (val, random)"
  rc=0; ablate val 0 "" || rc=1; ablate val 1 random || rc=1
  tail -n 3 logs/ablate_selected_heads_all_hulumed4b_val.log logs/ablate_selected_heads_all_hulumed4b_val_random.log
  (( rc == 0 )) && mark ablate
fi

if ! done_ eval; then
  log "eval_vqarad.sh"
  python eval_vqarad_mm_support_conflict_use_wrong_csv.py \
    --data_csv ./data/nc_cc_both_correct_rerun_tmp.csv \
    --image_root . \
    --model "$MODEL" \
    --out_dir eval-results_vqarad_hulumed4b_all \
    --position before_question \
    --dtype auto \
    --device_map auto \
    --limit 0 > logs/eval.log 2>&1 && mark eval
fi
log "done; stages: $(tr '\n' ' ' < STAGES)"
