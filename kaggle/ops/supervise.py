"""Launch Kaggle kernels, cancel any run stuck in QUEUED too long, re-push it, and
download outputs when it finishes.

Jobs are "<account>/<kernel>" pairs (kernel = folder under kaggle/experiments/).
  * phandai jobs are pushed directly with ../tools/kaggle4 (phandai's own credentials);
  * every other account goes through the Kaggle Team Control Plane (POST /api/batches),
    which owns those accounts' credentials. The control plane rewrites the kernel id.
Stuck runs are cancelled with the kaggle-cancel skill (signed-in browser profiles),
because Kaggle's public API never reports the session id that CancelKernelSession needs.

Usage (from the repo root, with the control plane's venv python):
  ../tools/kaggle-team-control-plane/.venv/bin/python kaggle/ops/supervise.py \
      phandai/kltn-sweep-medvigil-4bi-a biefsi/kltn-sweep-craftcue-4bi-a ...
Options: --queue-timeout-min 10 --max-attempts 8 --poll-sec 60

State: ~/.kltn-kaggle/supervisor-state.json (resumable). Outputs: outputs/kaggle/<kernel>/
(direct jobs) or the control plane's artifacts dir (recorded in the state file).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KAGGLE = REPO.parent / "tools" / "kaggle4"
CANCEL = REPO / ".agents" / "skills" / "kaggle-cancel" / "scripts" / "kaggle-cancel"
CP = "http://127.0.0.1:8775"
DIRECT_ACCOUNT = "phandai"
DIRECT_GPU_SLOTS = 2
STATE = Path(os.environ.get("KLTN_SUPERVISOR_STATE", Path.home() / ".kltn-kaggle" / "supervisor-state.json"))
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCEL_REQUESTED"}


def log(msg: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')} {msg}", flush=True)


def now() -> float:
    return time.time()


def sh(cmd: list[str], timeout: int = 300) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO)
    return "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "Warning" not in l)


def cp_get(path: str):
    with urllib.request.urlopen(f"{CP}{path}", timeout=30) as r:
        return json.loads(r.read().decode())


def cp_post(path: str, body: dict):
    req = urllib.request.Request(f"{CP}{path}", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def cp_account_ids() -> dict[str, str]:
    return {a["kaggle_username"]: a["id"] for a in cp_get("/api/accounts")["accounts"]}


# --- backends ---------------------------------------------------------------------------

def direct_push(kernel: str) -> str:
    out = sh([str(KAGGLE), "kernels", "push", "-p", f"kaggle/experiments/{kernel}"]).strip()
    last = out.splitlines()[-1] if out else ""
    if "successfully" in last:
        return "ok"
    if "GPU session" in last:
        return "busy"
    return "error: " + last[-300:]


def direct_status(kernel: str) -> str:
    out = sh([str(KAGGLE), "kernels", "status", f"{DIRECT_ACCOUNT}/{kernel}"], timeout=60)
    for tok in out.replace('"', " ").split():
        if tok.startswith("KernelWorkerStatus."):
            return tok.split(".", 1)[1]
    return "UNKNOWN"


def direct_download(kernel: str) -> str:
    dest = REPO / "outputs" / "kaggle" / kernel
    dest.mkdir(parents=True, exist_ok=True)
    sh([str(KAGGLE), "kernels", "output", f"{DIRECT_ACCOUNT}/{kernel}", "-p", str(dest)], timeout=1800)
    return str(dest)


def cp_submit(account: str, kernel: str) -> str:
    acct = cp_account_ids()[account]
    body = {"name": f"supervise {kernel}", "jobs": [{
        "account_id": acct, "experiment_name": kernel,
        "source_dir": str(REPO / "kaggle" / "experiments" / kernel), "kernel_slug": kernel,
        "metadata": {"accelerator": "gpu", "machine_shape": "NvidiaTeslaT4"}}]}
    batch = cp_post("/api/batches", body)["batch"]
    jobs = batch.get("jobs") or [j for j in cp_get("/api/jobs")["jobs"] if j.get("batch_id") == batch["id"]]
    return jobs[0]["id"]


def cp_job(job_id: str) -> dict:
    for j in cp_get("/api/jobs")["jobs"]:
        if j["id"] == job_id:
            return j
    return {}


# --- supervisor -------------------------------------------------------------------------

def load_state(jobs: list[str]) -> dict:
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    for j in jobs:
        st.setdefault(j, {"phase": "pending", "attempts": 0, "history": []})
    return st


def save_state(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))


def kill(job: str) -> bool:
    """Cancel via the kaggle-cancel skill. False if the run wasn't visible yet (retry next poll)."""
    log(f"{job}: queued too long -> kaggle-cancel kill")
    out = sh([str(CANCEL), "kill", job], timeout=600).strip()
    log("  " + out.replace("\n", "\n  "))
    # Kaggle's Active Events panel can lag behind the API status; don't wait 10 min on a miss.
    return "NOT FOUND" not in out


def step(job: str, s: dict, args) -> None:
    account, kernel = job.split("/", 1)
    direct = account == DIRECT_ACCOUNT
    phase = s["phase"]
    if phase in ("done", "failed", "gave_up"):
        return

    if phase in ("pending", "retry"):
        if phase == "retry" and now() < s.get("retry_at", 0):
            return
        if s["attempts"] >= args.max_attempts:
            s["phase"] = "gave_up"; log(f"{job}: gave up after {s['attempts']} attempts"); return
        if direct:
            busy = sum(1 for k, v in STATE_REF.items() if k.startswith(DIRECT_ACCOUNT + "/")
                       and v["phase"] in ("queued", "running", "cancelling"))
            if busy >= DIRECT_GPU_SLOTS:
                return
            r = direct_push(kernel)
            if r == "busy":
                return
            if r != "ok":
                s["phase"] = "failed"; s["error"] = r; log(f"{job}: push failed: {r}"); return
        else:
            s["cp_job"] = cp_submit(account, kernel)
        s["attempts"] += 1
        s["phase"], s["pushed_at"], s["queued_since"] = "queued", now(), now()
        s["history"].append({"attempt": s["attempts"], "pushed": datetime.now(timezone.utc).isoformat()})
        log(f"{job}: launched (attempt {s['attempts']})" + ("" if direct else f" cp_job={s['cp_job']}"))
        return

    # observe
    if direct:
        status = direct_status(kernel)
        if now() - s["pushed_at"] < 90 and status in TERMINAL:
            return  # status may still describe the previous version for a moment
    else:
        j = cp_job(s["cp_job"])
        cpst = j.get("status", "")
        status = (j.get("remote_status") or "").upper() or {"queued": "LOCAL_QUEUE", "submitting": "LOCAL_QUEUE"}.get(cpst, cpst.upper())
        if cpst == "succeeded":
            status = "COMPLETE"
        elif cpst in ("failed",) and status not in TERMINAL:
            status = "ERROR"
        elif cpst == "cancelled":
            status = "CANCELLED"
        if status == "QUEUED" and j.get("remote_status_since") and phase == "queued":
            # time the queue from when Kaggle accepted the run, not from local submit
            s["queued_since"] = datetime.fromisoformat(j["remote_status_since"]).timestamp()

    if status == "RUNNING" and phase != "running":
        s["phase"], s["started_at"] = "running", now()
        log(f"{job}: RUNNING after {(now() - s['queued_since']) / 60:.1f} min in queue")
    elif status == "QUEUED" and phase == "queued":
        if now() - s["queued_since"] > args.queue_timeout_min * 60:
            if kill(job):
                s["phase"] = "cancelling"; s["cancel_at"] = now()
    elif status == "COMPLETE":
        s["phase"] = "done"
        s["output"] = direct_download(kernel) if direct else cp_job(s["cp_job"]).get("output_dir")
        log(f"{job}: COMPLETE -> {s['output']}")
    elif status == "ERROR":
        s["phase"] = "failed"
        s["output"] = direct_download(kernel) if direct else cp_job(s["cp_job"]).get("output_dir")
        log(f"{job}: ERROR (log in {s['output']})")
    elif status.startswith("CANCEL"):
        if phase == "cancelling":
            s["phase"], s["retry_at"] = "retry", now() + args.retry_delay_sec
            log(f"{job}: cancelled; re-push in {args.retry_delay_sec}s")
        elif phase in ("queued", "running"):
            s["phase"] = "failed"; log(f"{job}: cancelled outside the supervisor; not retrying")
    elif phase == "cancelling" and now() - s["cancel_at"] > 180:
        kill(job); s["cancel_at"] = now()  # cancel didn't take within 3 min; try again


STATE_REF: dict = {}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="+", help="<account>/<kernel>")
    ap.add_argument("--queue-timeout-min", type=float, default=10)
    ap.add_argument("--max-attempts", type=int, default=8)
    ap.add_argument("--retry-delay-sec", type=int, default=120)
    ap.add_argument("--poll-sec", type=int, default=60)
    ap.add_argument("--reset", action="store_true", help="forget saved state for these jobs")
    args = ap.parse_args(argv)
    for j in args.jobs:
        if "/" not in j or not (REPO / "kaggle" / "experiments" / j.split("/", 1)[1]).is_dir():
            ap.error(f"bad job {j!r}: need <account>/<kernel> with kaggle/experiments/<kernel>/")
    global STATE_REF
    st = load_state([])
    if args.reset:
        for j in args.jobs:
            st.pop(j, None)
        save_state(st)  # load_state() below re-reads the file
    st = load_state(args.jobs)
    STATE_REF = st
    log(f"supervising {len(args.jobs)} jobs; queue timeout {args.queue_timeout_min} min")
    while True:
        for j in args.jobs:
            try:
                step(j, st[j], args)
            except Exception as exc:  # keep supervising the others
                log(f"{j}: error in step: {exc!r}")
            save_state(st)
        if all(st[j]["phase"] in ("done", "failed", "gave_up") for j in args.jobs):
            log("all jobs finished: " + ", ".join(f"{j}={st[j]['phase']}" for j in args.jobs))
            return 0
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
