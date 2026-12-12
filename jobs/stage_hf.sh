#!/usr/bin/env bash
# Stage one Hugging Face snapshot (pinned revision) into this kernel's output so GPU kernels can
# mount it via kernel_sources. CPU kernel with internet. Env: HF_REPO, HF_REVISION,
# HF_REPO_TYPE (model|dataset, default model), STAGE_NAME (folder under /kaggle/working/data).
set -euo pipefail
: "${HF_REPO:?}" "${HF_REVISION:?}" "${STAGE_NAME:?}"
DEST=/kaggle/working/data/$STAGE_NAME
export HF_HUB_DISABLE_XET=1
python - <<PY
import json, os
from pathlib import Path
from huggingface_hub import snapshot_download
import time
for attempt in range(8):
    try:
        path = snapshot_download(max_workers=2, repo_id="$HF_REPO", revision="$HF_REVISION", repo_type="${HF_REPO_TYPE:-model}",
                         local_dir="$DEST")
        break
    except Exception as error:
        if "429" not in str(error) or attempt == 7:
            raise
        time.sleep(min(300, 15 * 2 ** attempt))
size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
summary = {"repo": "$HF_REPO", "revision": "$HF_REVISION", "dest": "$DEST", "bytes": size}
(Path(os.environ["OUT_DIR"]) / "stage_summary.json").write_text(json.dumps(summary, indent=2))
print(summary)
PY
rm -rf "$DEST/.cache"
