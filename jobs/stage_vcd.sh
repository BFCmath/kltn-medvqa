#!/usr/bin/env bash
# One-time staging for the VCD reproduction (CPU kernel, internet). Like a docker image layer:
#  1. /tmp/vcd/py + /tmp/vcd/env: Python 3.9 and a venv with VCD's requirements.txt exactly as pinned
#     (torch 2.0.1, transformers 4.31.0, ...), plus CLIP ViT-L/14-336 in an HF cache (/tmp/vcd/hf).
#     Packed as vcd_env.tar.gz; the run job unpacks it to the same absolute path, so the venv works offline.
#  2. The 500 MSCOCO val2014 images used by VCD's POPE coco files (random / popular / adversarial).
# LLaVA-1.5-7B weights are staged separately (jobs/stage_hf.sh) to stay under Kaggle's 20 GB output limit.
set -euo pipefail
VCD_COMMIT=d6568ff
D=/kaggle/working/data; mkdir -p "$D/coco_val2014"
git clone -q https://github.com/DAMO-NLP-SG/VCD /tmp/VCD && git -C /tmp/VCD checkout -q $VCD_COMMIT
python -m pip install -q uv
export UV_PYTHON_INSTALL_DIR=/tmp/vcd/py
uv python install 3.9
uv venv /tmp/vcd/env --python 3.9
uv pip install --python /tmp/vcd/env/bin/python -r /tmp/VCD/requirements.txt pillow tqdm
/tmp/vcd/env/bin/python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
HF_HUB_DISABLE_XET=1 /tmp/vcd/env/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('openai/clip-vit-large-patch14-336', revision='ce19dc912ca5cd21c8a653c79e251e808ccabcd1',
                  cache_dir='/tmp/vcd/hf/hub', allow_patterns=['*.json','*.txt','pytorch_model.bin'])"
tar -C / -czf "$D/vcd_env.tar.gz" tmp/vcd
python - "$D/coco_val2014" <<'PY'
import json, sys, urllib.request, concurrent.futures as cf
from pathlib import Path
out = Path(sys.argv[1]); names = set()
for t in ("random", "popular", "adversarial"):
    for line in open(f"/tmp/VCD/experiments/data/POPE/coco/coco_pope_{t}.json"):
        names.add(json.loads(line)["image"])
def get(n):
    p = out / n
    if not p.exists():
        for a in range(5):
            try: urllib.request.urlretrieve(f"http://images.cocodataset.org/val2014/{n}", p); break
            except Exception: pass
    return p.exists()
with cf.ThreadPoolExecutor(16) as ex: ok = sum(ex.map(get, sorted(names)))
print("coco images", ok, "of", len(names))
assert ok == len(names)
PY
echo "$VCD_COMMIT" > "$D/VCD_COMMIT"; du -sh "$D"/*
