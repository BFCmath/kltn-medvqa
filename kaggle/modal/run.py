"""Run a jobs/<job>.sh on Modal exactly like a Kaggle kernel would.

Mapping (one Modal Volume "kltn-runs" per workspace):
  The volume is mounted at /kaggle/input, so every staged folder /kaggle/input/<x> is a real directory
  (jobs locate inputs with `find`, which does not follow symlinks). --inputs only checks they exist.
  /kaggle/working        -> /kaggle/input/<name>  (persists: re-running the same --name resumes)
  /kaggle/working/outputs                         small results (OUT_DIR), same as on Kaggle

Usage (from the repo root; push the branch first, the job clones it like the Kaggle runner):
  M=../tools/modal-venv/bin/modal
  MODAL_PROFILE=gstar $M run --detach kaggle/modal/run.py --job craft_full --name craft-modal \\
      --inputs hulumed-4b,vqa-rad-craft,kltn-craft-state --gpu L4 --env CRAFT_TRACE_CHUNKS="7 6" --hours 20
  # staging (CPU): --job stage_hf --name hulumed-4b --gpu none --env HF_REPO=...,HF_REVISION=...,STAGE_NAME=hulumed-4b
  # upload a local dataset folder:  $M volume put kltn-runs <local_dir> /<name>
  # read results:                   $M volume get kltn-runs /<name>/outputs <local_dir>
  # live log:                       $M app logs <app-id>   (or the run's URL)

Only use the workspaces phantrongdaideptrai and gstar (MODAL_PROFILE).
"""
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

REPO = "https://github.com/BFCmath/kltn-medvqa.git"
VOL = modal.Volume.from_name("kltn-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "git-lfs", "procps", "wget", "unzip", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.6.0", "torchvision==0.21.0",
        "transformers==4.57.1", "accelerate>=1.0", "datasets>=3.0", "qwen-vl-utils", "huggingface_hub[hf_transfer]",
        "pandas", "openpyxl", "numpy<2.3", "scipy", "scikit-learn", "matplotlib", "pillow", "tqdm",
        "sentencepiece", "protobuf", "safetensors", "einops", "timm",
        "opencv-python-headless", "decord", "ffmpeg-python", "imageio", "kaggle",
    )
)

app = modal.App("kltn-run", image=image)


def _sh(cmd: str, log, env=None, cwd=None) -> int:
    log.write(f"\n$ {cmd}\n"); log.flush()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        sys.stdout.write(line); sys.stdout.flush(); log.write(line)
    log.flush()
    return p.wait()


@app.function(volumes={"/kaggle/input": VOL}, timeout=24 * 3600, max_inputs=1)  # fresh container per run: warm reuse kept stale volume views
def run_job(job: str, name: str, ref: str, inputs: list[str], job_env: dict[str, str]) -> dict:
    # A reused warm container keeps its old view of the volume: pick up files written since (e.g. synced shards).
    try:
        VOL.reload()
    except Exception as e:  # reload refuses while files are open; a fresh container is already current
        print("volume reload skipped:", e)
    work = Path("/kaggle/input") / name
    work.mkdir(parents=True, exist_ok=True)
    if Path("/kaggle/working").exists() or Path("/kaggle/working").is_symlink():
        os.remove("/kaggle/working")
    os.symlink(work, "/kaggle/working")
    for x in inputs:
        if not (Path("/kaggle/input") / x).is_dir():
            raise FileNotFoundError(f"input {x!r} not in volume kltn-runs")
    # Modal mounts the volume through a symlink; plain `find /kaggle/input` would not enter it.
    # Jobs call `find /kaggle/input ...`, so put a find in front that follows command-line symlinks (-H).
    shim = Path("/usr/local/bin/find")
    shim.write_text('#!/bin/sh\ncase "$1" in -H|-L|-P) exec /usr/bin/find "$@";; esac\nexec /usr/bin/find -H "$@"\n')
    shim.chmod(0o755)

    stop = threading.Event()

    def committer():  # persist progress even if the container is killed at the timeout
        while not stop.wait(300):
            try:
                VOL.commit()
            except Exception as e:  # noqa: BLE001
                print(f"[modal] commit failed: {e}", flush=True)
    threading.Thread(target=committer, daemon=True).start()

    out = Path("/kaggle/working/outputs"); out.mkdir(parents=True, exist_ok=True)
    src_dir = Path("/tmp/kltn/src")
    # Modal can reuse a warm container for the next call: clear the last call's checkout and result.
    import shutil; shutil.rmtree("/tmp/kltn", ignore_errors=True)
    (out / "result.json").unlink(missing_ok=True)
    t0 = time.time(); summary = {"job": job, "name": name, "ref": ref, "env": job_env, "inputs": inputs}
    with open(out / "run.log", "a") as log:
        code = _sh(f"git clone --depth 1 --branch {shlex.quote(ref)} --recurse-submodules --shallow-submodules "
                   f"{REPO} {src_dir}", log)
        if code == 0:
            summary["commit"] = subprocess.run(["git", "-C", str(src_dir), "rev-parse", "HEAD"],
                                               capture_output=True, text=True).stdout.strip()
            _sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true", log)
            _sh("find /kaggle/input/ -maxdepth 2 | head -30", log)
            env = dict(os.environ, OUT_DIR=str(out), WORK_DIR="/tmp/kltn", HF_HOME="/tmp/kltn/hf",
                       PYTHONPATH=str(src_dir), KLTN_PLATFORM="modal", **job_env)
            code = _sh(f"bash {'-x ' if job_env.get('KLTN_XTRACE') else ''}jobs/{job}.sh", log, env=env, cwd=src_dir)
        summary["exit_code"] = code
        summary["minutes"] = round((time.time() - t0) / 60, 1)
    import json
    (out / "result.json").write_text(json.dumps(summary, indent=2))
    stop.set(); VOL.commit()
    print(json.dumps(summary), flush=True)
    return summary


@app.local_entrypoint()
def main(job: str, name: str, inputs: str = "", gpu: str = "L4", env: str = "", ref: str = "craft-repro",
         hours: float = 20, cpu: float = 4, memory_gb: int = 32):
    if os.environ.get("MODAL_PROFILE", "phantrongdaideptrai") not in ("phantrongdaideptrai", "gstar"):
        sys.exit("use MODAL_PROFILE=phantrongdaideptrai or gstar (phantrongdaimath has no GPU access)")
    job_env = dict(kv.split("=", 1) for kv in shlex.split(env.replace(",", " "))) if env else {}
    opts = dict(timeout=int(hours * 3600), cpu=cpu, memory=memory_gb * 1024)
    if gpu.lower() != "none":
        opts["gpu"] = gpu
    fn = run_job.with_options(**opts)
    print(fn.remote(job, name, ref, [x for x in inputs.split(",") if x], job_env))
