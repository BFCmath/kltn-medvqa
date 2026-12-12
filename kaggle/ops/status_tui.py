"""Live terminal view of every Kaggle job the supervisor manages (like `watch -n 1 nvidia-smi`).

Reads only local files: the supervisor state files (~/.kltn-kaggle/supervisor*.json) and logs,
so refreshing every second costs no Kaggle API calls. The supervisor itself polls Kaggle about
once a minute, so states can be up to ~1 min behind Kaggle.

  python3 kaggle/ops/status_tui.py            # refresh every 1 s, Ctrl-C to quit
  python3 kaggle/ops/status_tui.py -n 5       # every 5 s
  python3 kaggle/ops/status_tui.py --once     # print once (for scripts)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HOME = Path.home() / ".kltn-kaggle"
CP = "http://127.0.0.1:8775"
SLOTS_PER_ACCOUNT = 2

RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
COLORS = {"running": "\033[32m", "queued": "\033[33m", "cancelling": "\033[35m", "retry": "\033[36m",
          "pending": "\033[2m", "done": "\033[1;32m", "failed": "\033[31m", "gave_up": "\033[1;31m"}
ORDER = ["running", "queued", "cancelling", "retry", "pending", "failed", "gave_up", "done"]


def fmt_dur(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "-"
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def load_jobs() -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(HOME / "supervisor*.json"))):
        try:
            state = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            continue  # file mid-write; next refresh picks it up
        for job, s in state.items():
            account, kernel = job.split("/", 1)
            rows.append({"account": account, "kernel": kernel, **s})
    # A job moved to another account leaves its old entry behind as failed; hide it.
    live = {r["kernel"] for r in rows if r["phase"] not in ("failed", "gave_up")}
    return [r for r in rows if not (r["phase"] in ("failed", "gave_up") and r["kernel"] in live)]


def describe(r: dict, now: float) -> tuple[str, str]:
    """(time column, detail column) for a job row."""
    phase = r["phase"]
    if phase == "running":
        return fmt_dur(now - r.get("started_at", now)), f"queued {fmt_dur(r['started_at'] - r['queued_since'])} first" if r.get("queued_since") else ""
    if phase == "queued":
        return fmt_dur(now - r.get("queued_since", now)), "auto-cancel at 10m"
    if phase == "cancelling":
        return fmt_dur(now - r.get("cancel_at", now)), "cancel sent, waiting for Kaggle"
    if phase == "retry":
        left = r.get("retry_at", now) - now
        return (fmt_dur(left), "until re-push") if left > 0 else ("", "cancelled; waiting for a free GPU slot")
    if phase in ("done", "failed"):
        return "", r.get("error") or r.get("output") or ""
    if phase == "gave_up":
        return "", f"stopped after {r['attempts']} attempts"
    return "", "waiting for a free GPU slot"


def control_plane() -> str:
    try:
        with urllib.request.urlopen(f"{CP}/api/accounts", timeout=1) as resp:
            accounts = json.loads(resp.read())["accounts"]
    except Exception:
        return f"control plane: {COLORS['failed']}down{RESET} ({CP})"
    parts = []
    for a in accounts:
        ok = not a.get("remote_reconciliation_required")
        parts.append(f"{a['kaggle_username']}:{'ready' if ok else COLORS['failed'] + 'blocked' + RESET}")
    return "control plane: up  " + "  ".join(parts) + f"   dashboard http://127.0.0.1:3100"


def recent_log_lines(n: int) -> list[str]:
    lines = []
    for path in glob.glob(str(HOME / "supervisor*.log")):
        try:
            with open(path, errors="replace") as fh:
                tail = fh.readlines()[-n * 2:]
        except OSError:
            continue
        lines += [l.rstrip() for l in tail if l[:2].isdigit() and ":" in l[:8]]
    lines.sort(key=lambda l: l[:8])  # same day, HH:MM:SS prefix
    return lines[-n:]


def render(log_lines: int) -> str:
    now = time.time()
    width = shutil.get_terminal_size((120, 40)).columns
    jobs = load_jobs()
    jobs.sort(key=lambda r: (ORDER.index(r["phase"]) if r["phase"] in ORDER else 99, r["account"], r["kernel"]))

    out = [f"{BOLD}KLTN Kaggle jobs{RESET}   {datetime.now():%Y-%m-%d %H:%M:%S}   "
           f"{DIM}(supervisor polls Kaggle ~1/min){RESET}", control_plane(), ""]

    # per-account GPU slots
    per = {}
    for r in jobs:
        a = per.setdefault(r["account"], {"busy": 0, "waiting": 0, "done": 0, "failed": 0})
        if r["phase"] in ("running", "queued", "cancelling"):
            a["busy"] += 1
        elif r["phase"] in ("pending", "retry"):
            a["waiting"] += 1
        elif r["phase"] == "done":
            a["done"] += 1
        else:
            a["failed"] += 1
    for acct, a in sorted(per.items()):
        bar = "█" * a["busy"] + "░" * max(0, SLOTS_PER_ACCOUNT - a["busy"])
        out.append(f"  {acct:<9} GPU slots [{bar}] {a['busy']}/{SLOTS_PER_ACCOUNT}   waiting {a['waiting']}   "
                   f"done {a['done']}   failed {a['failed']}")
    out.append("")

    hdr = f"  {'ACCOUNT':<9} {'KERNEL':<28} {'STATE':<11} {'TIME':>7}  {'TRY':>3}  DETAIL"
    out.append(BOLD + hdr + RESET)
    for r in jobs:
        t, detail = describe(r, now)
        phase = r["phase"]
        row = (f"  {r['account']:<9} {r['kernel'][:28]:<28} {COLORS.get(phase, '')}{phase:<11}{RESET} "
               f"{t:>7}  {r.get('attempts', 0):>3}  {DIM}{detail}{RESET}")
        out.append(row)
    if not jobs:
        out.append(f"  {DIM}no supervisor state in {HOME}{RESET}")

    counts = {p: sum(r["phase"] == p for r in jobs) for p in ORDER}
    out += ["", "  " + "  ".join(f"{COLORS[p]}{p} {c}{RESET}" for p, c in counts.items() if c), ""]
    out.append(BOLD + "  recent events" + RESET)
    out += ["  " + l[: width - 4] for l in recent_log_lines(log_lines)]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--interval", type=float, default=1.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--log-lines", type=int, default=8)
    args = ap.parse_args(argv)
    if args.once:
        print(render(args.log_lines))
        return 0
    try:
        sys.stdout.write("\033[?25l")  # hide cursor
        while True:
            frame = render(args.log_lines)
            sys.stdout.write("\033[H\033[2J" + frame + "\n")
            sys.stdout.flush()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0
    finally:
        sys.stdout.write("\033[?25h" + RESET)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
