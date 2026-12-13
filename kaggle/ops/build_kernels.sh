#!/usr/bin/env bash
# Regenerate every competitor-sweep Kaggle kernel folder (kaggle/experiments/ is git-ignored,
# so this file is the record of exactly what was launched). Usage: kaggle/ops/build_kernels.sh [owner]
set -euo pipefail
cd "$(dirname "$0")/../.."
OWNER=${1:-phandai}
REF=competitor-sweep
Q3_4B=qwen-lm/qwen-3-vl/transformers/4b-instruct/1
Q25_7B=qwen-lm/qwen2.5-vl/transformers/7b-instruct/2   # version 2: /1 does not mount
SPLIT_A=vanilla,craft,hdas,vcd,vcd_pccd,sprg
SPLIT_B=vanilla,viper,trust_image,cot,echo_negative

mk() {  # mk <name> <job> [make_kernel args...]  (honours OWNER=replace-me for control-plane jobs)
  local name=$1 job=$2; shift 2
  local d; d=$(python3 tools/make_kernel.py "$job" --ref "$REF" --name "$name" "$@")
  sed -i.bak "s#\"replace-me/#\"$OWNER/#" "$d/kernel-metadata.json" && rm -f "$d/kernel-metadata.json.bak"
  echo "$d"
}
T4=(--machine-shape NvidiaTeslaT4)

# --- staging (CPU, internet): write /kaggle/working/data/<bench> as kernel output -----------
mk kltn-stage-medvigil  stage_medvigil  --accelerator cpu
mk kltn-stage-echobench stage_echobench --accelerator cpu
mk kltn-stage-medr2     stage_medr2     --accelerator cpu
mk kltn-stage-medqa-mm  stage_medqa_mm  --accelerator cpu   # private only: MedXpertQA forbids sharing
mk kltn-stage-hulumed-4b stage_hf --accelerator cpu --env HF_REPO=ZJU-AI4H/Hulu-Med-4B \
   --env HF_REVISION=caec06b4421e6ede4a1927155c7c25ffb92f1a5c --env STAGE_NAME=hulumed-4b

# --- sweep: Qwen3-VL-4B-Instruct × benchmark × split --------------------------------------
mk kltn-sweep-craftcue-4bi-a sweep "${T4[@]}" --model $Q3_4B --dataset nguyenan301/slake-medical-vqa \
   --dataset phandai/vqa-rad-craft --env BENCH=craft_cue --env MODEL_VARIATION=4b-instruct \
   --env METHODS=vanilla,craft,hdas,vcd,vcd_pccd
# craftcue-b runs on biefsi via the control plane, which wants the "replace-me/" id:
OWNER=replace-me mk kltn-sweep-craftcue-4bi-b sweep "${T4[@]}" --model $Q3_4B --dataset nguyenan301/slake-medical-vqa \
   --dataset phandai/vqa-rad-craft --env BENCH=craft_cue --env MODEL_VARIATION=4b-instruct \
   --env METHODS=$SPLIT_B,sprg
for bench in medvigil echobench medr2; do
  limit=300; [[ $bench == medvigil ]] && limit=0          # 0 = all cases
  for s in a b; do
    methods=$SPLIT_A; [[ $s == b ]] && methods=$SPLIT_B
    mk kltn-sweep-$bench-4bi-$s sweep "${T4[@]}" --model $Q3_4B --kernel-source $OWNER/kltn-stage-$bench \
       --env BENCH=$bench --env DATA_SLUG=kltn-stage-$bench --env MODEL_VARIATION=4b-instruct \
       --env METHODS=$methods --env LIMIT=$limit
  done
done
for s in a b; do   # MedQA-MM: 1,000 cases x 4 input ablations; private staging, so phandai only
  methods=$SPLIT_A; [[ $s == b ]] && methods=$SPLIT_B
  mk kltn-sweep-medqa-mm-4bi-$s sweep "${T4[@]}" --model $Q3_4B --kernel-source $OWNER/kltn-stage-medqa-mm \
     --env BENCH=medqa_mm --env DATA_SLUG=kltn-stage-medqa-mm --env MODEL_VARIATION=4b-instruct \
     --env METHODS=$methods --env LIMIT=0
done

# --- reproduction of the competitors' own numbers ------------------------------------------
# HDAS_DTYPE=bf16: in fp16 every Qwen2.5-VL-7B logit was NaN (run of 2026-12-12), so all preds were "no".
# bf16 is slow on T4 (~5h per full SLAKE pass), so the work is split over two kernels. SLAKE's frozen
# eval already finished in the 2026-12-12 run (flip 38.73 -> 29.64); only its re-identification is left.
mk kltn-repro-hdas repro_hdas_kaggle "${T4[@]}" --model $Q25_7B \
   --dataset nguyenan301/slake-medical-vqa --dataset phandai/vqa-rad-craft --env HDAS_DTYPE=bf16 \
   --env HDAS_DATASETS=vqarad
mk kltn-repro-hdas-slakeid repro_hdas_kaggle "${T4[@]}" --model $Q25_7B \
   --dataset nguyenan301/slake-medical-vqa --dataset phandai/vqa-rad-craft --env HDAS_DTYPE=bf16 \
   --env HDAS_DATASETS=slake --env HDAS_STEPS=identify
mk kltn-repro-craft-hulu4b repro_craft_kaggle "${T4[@]}" --kernel-source $OWNER/kltn-stage-hulumed-4b \
   --dataset phandai/vqa-rad-craft --env MODEL_KIND=hulumed-4b --env POSITIONS=before_question
