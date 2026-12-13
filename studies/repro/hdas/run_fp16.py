"""Run HD-AS's CLI on T4 with a chosen dtype, keeping the upstream eager loader.

HDAS_DTYPE: fp16 (default; T4 has no native bf16), bf16 or fp32.
HDAS_VISION_ATTN: attention for the vision tower only (default sdpa; "" = upstream eager).
HDAS_DIAG_N: print the first N yes/no forward results per process (default 8), with a
running count of non-finite logits. Upstream sets the ground truth of every biased
prompt to "no", so a model that answers "no" to everything (e.g. NaN logits in fp16,
where `p_yes >= p_no` is False) never flips and HD-AS identify finds no scores.
"""
import importlib
import math
import os
import sys
from functools import wraps
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "analysis"))
from vlm_loading import load_vlm

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
DTYPE = DTYPES[os.environ.get("HDAS_DTYPE", "fp16")]
DIAG_N = int(os.environ.get("HDAS_DIAG_N", "8"))


VISION_ATTN = os.environ.get("HDAS_VISION_ATTN", "sdpa")  # "" keeps upstream eager


def _vision_tower(obj):
    for path in ("visual", "model.visual"):
        cur = obj
        for part in path.split("."):
            cur = getattr(cur, part, None)
        if cur is not None:
            return cur
    return None


@wraps(load_vlm)
def load_with_dtype(*args, **kwargs):
    kwargs["torch_dtype"] = DTYPE
    out = load_vlm(*args, **kwargs)
    # HD-AS rescales language-model heads only. The vision encoder's eager attention at full
    # VQA-RAD resolution needs ~5GiB of activations on one T4 (OOM), and SDPA computes the same
    # attention without the extra fp32 softmax copy, so switch only the vision tower.
    if VISION_ATTN:
        for obj in out if isinstance(out, (tuple, list)) else (out,):
            visual = _vision_tower(obj)
            if visual is not None and getattr(visual, "config", None) is not None:
                visual.config._attn_implementation = VISION_ATTN
                print(f"[diag] vision tower attention -> {visual.config._attn_implementation}", flush=True)
                break
    return out


def with_diagnostics(fn):
    seen = {"n": 0, "nonfinite": 0, "yes": 0}

    @wraps(fn)
    def wrapper(*args, **kwargs):
        out = fn(*args, **kwargs)
        seen["n"] += 1
        seen["yes"] += out["pred"] == "yes"
        if not all(math.isfinite(out[k]) for k in ("logit_yes", "logit_no")):
            seen["nonfinite"] += 1
        if seen["n"] <= DIAG_N or seen["n"] % 200 == 0:
            print(f"[diag] forward #{seen['n']}: pred={out['pred']} p_yes={out['p_yes']} p_no={out['p_no']} "
                  f"logits=({out['logit_yes']}, {out['logit_no']}) | so far yes={seen['yes']} "
                  f"nonfinite={seen['nonfinite']}", flush=True)
        return out

    return wrapper


if __name__ == "__main__":
    entrypoint = sys.argv.pop(1)
    print(f"[diag] HD-AS {entrypoint} dtype={DTYPE}", flush=True)
    importlib.import_module("vlm_loading").load_vlm = load_with_dtype
    eval_forward = importlib.import_module("medical.common.eval_forward")
    eval_forward.run_forward_yesno = with_diagnostics(eval_forward.run_forward_yesno)
    # Modules that did `from ... import run_forward_yesno` before this point keep the old
    # reference, so patch any already-imported medical.* module too.
    for name, mod in list(sys.modules.items()):
        if name.startswith("medical.") and getattr(mod, "run_forward_yesno", None) is not None:
            mod.run_forward_yesno = eval_forward.run_forward_yesno
    module = importlib.import_module(f"medical.methods.hdas.{entrypoint}")
    if getattr(module, "run_forward_yesno", None) is not None:
        module.run_forward_yesno = eval_forward.run_forward_yesno
    module.main()
