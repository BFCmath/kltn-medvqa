"""Launch Kaggle kernels, cancel any run stuck in QUEUED too long, re-push it, and
download outputs when it finishes.

Jobs are "<account>/<kernel>" pairs (kernel = folder under kaggle/experiments/).
Every account is pushed directly with ../tools/kaggle4 (no control plane):
  * phandai uses ~/.kaggle/credentials.json;
  * other accounts use the token in the env var named by ~/.kltn-kaggle/accounts.json
    ({"hcmuser": "KCP_KAGGLE_MEMBER_02", ...}), read from ~/.kcp/credentials.env.
The kernel id in kernel-metadata.json is rewritten to <account>/<kernel> in a temp copy.
Stuck runs are cancelled with the kaggle-cancel skill (signed-in browser profiles),
because Kaggle's public API never reports the session id that CancelKernelSession needs.

Usage (from the repo root, with the control plane's venv python):
  ../tools/kaggle-team-control-plane/.venv/bin/python kaggle/ops/supervise.py \
      phandai/<kernel> biefsi/<kernel> ...
Options: --queue-timeout-min 10 --max-attempts 8 --poll-sec 60

State: ~/.kltn-kaggle/supervisor-state.json (resumable). Outputs: outputs/kaggle/<kernel>/,
except kernels named kltn-stage-* (multi-GB staging; they stay on Kaggle) or with --no-download.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KAGGLE = REPO.parent / "tools" / "kaggle4"
CANCEL = REPO / ".agents" / "skills" / "kaggle-cancel" / "scripts" / "kaggle-cancel"
DIRECT_ACCOUNT = "phandai"
STATE = Path(os.environ.get("KLTN_SUPERVISOR_STATE", Path.home() / ".kltn-kaggle" / "supervisor-state.json"))
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCEL_REQUESTED"}


def log(msg: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')} {msg}", flush=True)


def now() -> float:
    return time.time()


def sh(cmd: list[str], timeout: int = 300) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO)
    return "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "Warning" not in l)


ACCOUNTS = Path.home() / ".kltn-kaggle" / "accounts.json"
CREDS = Path.home() / ".kcp" / "credentials.env"
GPU_SLOTS = 2  # Kaggle's per-account GPU session limit


def _creds_env() -> dict[str, str]:
    out = {}
    for line in CREDS.read_text().splitlines() if CREDS.exists() else []:
        line = line.strip().removeprefix("export ").strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("'\"")
    return out


def account_env(account: str) -> dict[str, str]:
    env = dict(os.environ)
    if account == DIRECT_ACCOUNT:
        return env
    var = json.loads(ACCOUNTS.read_text())[account]
    env["KAGGLE_API_TOKEN"] = _creds_env()[var]
    env["KAGGLE_CONFIG_DIR"] = str(Path.home() / ".kltn-kaggle" / "cfg" / account)  # empty: token only
    Path(env["KAGGLE_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    env.pop("KAGGLE_USERNAME", None); env.pop("KAGGLE_KEY", None)
    return env


def ksh(account: str, args: list[str], timeout: int = 300) -> str:
    p = subprocess.run([str(KAGGLE), *args], capture_output=True, text=True, timeout=timeout,
                       cwd=REPO, env=account_env(account))
    return "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "Warning" not in l)


# --- backend (Kaggle CLI, per account) ----------------------------------------------------

def push(account: str, kernel: str) -> str:
    src = REPO / "kaggle" / "experiments" / kernel
    with tempfile.TemporaryDirectory() as d:
        for f in src.iterdir():
            if f.is_file():
                shutil.copy(f, d)
        meta = json.loads((Path(d) / "kernel-metadata.json").read_text())
        meta["id"] = f"{account}/{kernel}"
        meta["kernel_sources"] = [s if not s.startswith("replace-me/") else f"{account}/" + s.split("/", 1)[1]
                                  for s in meta.get("kernel_sources", [])]
        (Path(d) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        out = ksh(account, ["kernels", "push", "-p", d]).strip()
    last = out.splitlines()[-1] if out else ""
    if "successfully" in last:
        return "ok"
    if "GPU session" in last or "concurrent" in last.lower():
        return "busy"
    return "error: " + last[-300:]


def status_of(account: str, kernel: str) -> str:
    out = ksh(account, ["kernels", "status", f"{account}/{kernel}"], timeout=60)
    for tok in out.replace('"', " ").split():
        if tok.startswith("KernelWorkerStatus."):
            return tok.split(".", 1)[1]
    return "UNKNOWN"


def download(account: str, kernel: str, args) -> str:
    if args.no_download or kernel.startswith("kltn-stage-"):
        return f"kaggle:{account}/{kernel} (not downloaded)"
    dest = REPO / "outputs" / "kaggle" / kernel
    dest.mkdir(parents=True, exist_ok=True)
    ksh(account, ["kernels", "output", f"{account}/{kernel}", "-p", str(dest)], timeout=1800)
    return str(dest)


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
    phase = s["phase"]
    if phase in ("done", "failed", "gave_up"):
        return

    if phase in ("pending", "retry"):
        if phase == "retry" and now() < s.get("retry_at", 0):
            return
        if s["attempts"] >= args.max_attempts:
            s["phase"] = "gave_up"; log(f"{job}: gave up after {s['attempts']} attempts"); return
        busy = sum(1 for k, v in STATE_REF.items() if k.startswith(account + "/")
                   and v["phase"] in ("queued", "running", "cancelling"))
        if busy >= GPU_SLOTS:
            return
        r = push(account, kernel)
        if r == "busy":
            return
        if r != "ok":
            s["phase"] = "failed"; s["error"] = r; log(f"{job}: push failed: {r}"); return
        s["attempts"] += 1
        s["phase"], s["pushed_at"], s["queued_since"] = "queued", now(), now()
        s["history"].append({"attempt": s["attempts"], "pushed": datetime.now(timezone.utc).isoformat()})
        log(f"{job}: launched (attempt {s['attempts']})")
        return

    # observe
    status = status_of(account, kernel)
    if now() - s["pushed_at"] < 90 and status in TERMINAL:
        return  # status may still describe the previous version for a moment

    if status == "RUNNING" and phase != "running":
        s["phase"], s["started_at"] = "running", now()
        log(f"{job}: RUNNING after {(now() - s['queued_since']) / 60:.1f} min in queue")
    elif status == "QUEUED" and phase == "queued":
        if now() - s["queued_since"] > args.queue_timeout_min * 60:
            if kill(job):
                s["phase"] = "cancelling"; s["cancel_at"] = now()
    elif status == "COMPLETE":
        s["phase"] = "done"
        s["output"] = download(account, kernel, args)
        log(f"{job}: COMPLETE -> {s['output']}")
    elif status == "ERROR":
        s["phase"] = "failed"
        s["output"] = download(account, kernel, args)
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
    ap.add_argument("--no-download", action="store_true", help="leave outputs on Kaggle")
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
