"""Run HD-AS's CLI with a fp16 load on T4, keeping the upstream eager loader."""
import importlib
import sys
from functools import wraps
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "analysis"))
from vlm_loading import load_vlm


@wraps(load_vlm)
def load_in_half(*args, **kwargs):
    kwargs["torch_dtype"] = torch.float16
    return load_vlm(*args, **kwargs)


if __name__ == "__main__":
    entrypoint = sys.argv.pop(1)
    importlib.import_module("vlm_loading").load_vlm = load_in_half
    importlib.import_module(f"medical.methods.hdas.{entrypoint}").main()
