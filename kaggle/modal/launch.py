"""Start a jobs/<job>.sh run on Modal that keeps going when this Mac sleeps or goes offline.

`modal run --detach` still stopped every run when the Mac lost internet (2026-12-13 20:33), so runs are
started with .spawn() on the *deployed* app instead. One-time per workspace (and after editing run.py):
  MODAL_PROFILE=<ws> ../tools/modal-venv/bin/modal deploy kaggle/modal/run.py
Then:
  MODAL_PROFILE=<ws> ../tools/modal-venv/bin/python kaggle/modal/launch.py --job craft_full --name craft-modal \\
      --gpu L4 --hours 20 --env 'CRAFT_SCAN=accel' --env 'CRAFT_TRACE_CHUNKS=2 3'
Prints the call id; results land in the volume under /<name>/ (outputs/result.json when done).
Workspaces: phantrongdaideptrai, gstar only.
"""
import argparse
import os
import sys

import modal

ap = argparse.ArgumentParser()
ap.add_argument("--job", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--inputs", default="")
ap.add_argument("--gpu", default="L4")
ap.add_argument("--env", action="append", default=[], help="K=V, repeatable (values may contain spaces)")
ap.add_argument("--ref", default="craft-repro")
ap.add_argument("--hours", type=float, default=20)
ap.add_argument("--cpu", type=float, default=4)
ap.add_argument("--memory-gb", type=int, default=32)
a = ap.parse_args()
if os.environ.get("MODAL_PROFILE", "phantrongdaideptrai") not in ("phantrongdaideptrai", "gstar"):
    sys.exit("use MODAL_PROFILE=phantrongdaideptrai or gstar")
opts = dict(timeout=int(a.hours * 3600), cpu=a.cpu, memory=a.memory_gb * 1024)
if a.gpu.lower() != "none":
    opts["gpu"] = a.gpu
fn = modal.Function.from_name("kltn-run", "run_job").with_options(**opts)
call = fn.spawn(a.job, a.name, a.ref, [x for x in a.inputs.split(",") if x], dict(kv.split("=", 1) for kv in a.env))
print(f"spawned {a.job} as {a.name}: call {call.object_id}")
