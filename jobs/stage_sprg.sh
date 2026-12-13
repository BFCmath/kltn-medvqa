#!/usr/bin/env bash
# One-time staging for the SPRG reproduction (CPU kernel, internet): InternVL3.5-8B at a pinned revision and the
# MedHEval benchmark files SPRG evaluates on (MM-VisHal = SLAKE + VQA-RAD fine-grained pairs) plus MedHEval's
# close-ended evaluator, at a pinned commit. Output: /kaggle/working/data/{internvl3_5-8b,medheval}.
set -euo pipefail
export HF_HUB_DISABLE_XET=1
D=/kaggle/working/data; mkdir -p "$D/medheval"
python - <<'PY'
import time
from huggingface_hub import snapshot_download
for attempt in range(8):
    try:
        snapshot_download("OpenGVLab/InternVL3_5-8B", revision="9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79",
                          local_dir="/kaggle/working/data/internvl3_5-8b", max_workers=4); break
    except Exception as e:
        if attempt == 7: raise
        print("retry", e); time.sleep(min(300, 15 * 2 ** attempt))
PY
rm -rf "$D/internvl3_5-8b/.cache"
C=7f7d980e676890ed99513f4629fd4d5af19bc8b9
git clone -q --filter=blob:none --no-checkout https://github.com/Aofei-Chang/MedHEval "$D/medheval/repo"
git -C "$D/medheval/repo" checkout -q "$C" -- benchmark_data/Visual_Misinterpretation_Hallucination code/evaluation/close_ended_evaluation
rm -rf "$D/medheval/repo/.git"; echo "$C" > "$D/medheval/COMMIT"
du -sh "$D"/*; find "$D/medheval" -type f | head -20
