# Kaggle runbook

Everything here runs from the repo root (`kltn-medvqa/`) on the working branch.
Kaggle kernels clone this repo at that branch at run time, so **push code before pushing a kernel**.
The skill `.agents/skills/kaggle-runs/` is the short version of this page.

The Kaggle Team Control Plane (KCP, `../tools/kaggle-team-control-plane`) is **deprecated** (2026-12-13):
it downloaded every output in full (a 17 GB staging output filled the disk) and stalled its queue on
stale records. All accounts are now pushed directly with the Kaggle CLI.

## Pieces

| File | What it does |
|---|---|
| `kaggle/runner/main.py.tmpl` | Kernel entry point: clones the repo at `REF`, installs `requirements-kaggle.txt`, runs `bash jobs/<job>.sh` with `OUT_DIR`, `WORK_DIR`, `HF_HOME` and the job's env. |
| `tools/make_kernel.py` | Writes one kernel folder into `kaggle/experiments/<name>/` (git-ignored). |
| **`kaggle/ops/supervise.py <account>/<kernel>...`** | **Launcher.** Pushes each job straight to Kaggle on its account, keeps at most 2 GPU runs per account, cancels any run still `QUEUED` after `--queue-timeout-min` (default 10) and re-pushes it (up to `--max-attempts` 8), downloads small outputs when it finishes. |
| **`kaggle/ops/status_tui.py`** | Live terminal view of every supervised job: GPU slots per account, state, time in state, attempts, recent events. Reads only local state/log files. `--once` prints once. |
| `.agents/skills/kaggle-cancel/` | Cancels queued/running runs on any signed-in account (browser profiles; the API can't). |
| `kaggle/ops/kaggle_browser.py` | Implementation behind kaggle-cancel. |
| `kaggle/ops/pushq.sh <name>...` | Older: pushes phandai kernels in order, retrying at the 2-GPU-session limit. |
| `../tools/kaggle4` | Kaggle CLI forced onto IPv4 (this network's IPv6 route hangs). Its venv is `../tools/kaggle-team-control-plane/.venv` (Python 3.12 + `kaggle six playwright`); recreate it if deleted. |

## Accounts and credentials

- **phandai**: `~/.kaggle/credentials.json`.
- **Other accounts**: `~/.kltn-kaggle/accounts.json` maps each username to the name of an env var in
  `~/.kcp/credentials.env` that holds its API token, e.g. `{"hcmuser": "KCP_KAGGLE_MEMBER_02"}`.
  The supervisor sets `KAGGLE_API_TOKEN` from it per call. Never print or commit token values.
- The kernel id in `kernel-metadata.json` is rewritten to `<account>/<kernel>` in a temp copy at push
  time, so one kernel folder can be pushed to any account.
- pthnhan is not used.

## Launching

```bash
PY=../tools/kaggle-team-control-plane/.venv/bin/python
KLTN_SUPERVISOR_STATE=~/.kltn-kaggle/supervisor-<name>.json \
  $PY -u kaggle/ops/supervise.py <account>/<kernel> ... 2>&1 | tee -a ~/.kltn-kaggle/supervisor-<name>.log
```

- One state file per supervisor instance (`KLTN_SUPERVISOR_STATE`); `--reset` forgets saved state for
  the listed jobs (use it to launch a new version of a finished kernel).
- **Outputs**: downloaded to `outputs/kaggle/<kernel>/`, except kernels named `kltn-stage-*` (multi-GB
  weights; they stay on Kaggle and are mounted by later runs) or with `--no-download`.
- Two supervisors must not push to the same account: each one only counts its own jobs against the
  2-GPU-session limit.

## Resumable jobs ("docker layers")

Long jobs (e.g. `jobs/craft_full.sh`) keep their state under `/kaggle/working/<name>/` with a `STAGES`
file and skip finished stages when that state is mounted again.

- **Kaggle does not mount a failed or cancelled run's output** as a kernel source. To carry state from
  such a run, download it and upload it as a private dataset (e.g. `phandai/kltn-craft-state`), then mount
  that dataset in the next session.
- A stage that cannot finish in one 12 h session must save partial results itself (CRAFT's layer trace
  runs in 8 chunks, each saved on completion).

## Cancelling runs: the kaggle-cancel skill

```bash
CMD=.agents/skills/kaggle-cancel/scripts/kaggle-cancel
$CMD status                                   # which accounts have a valid saved sign-in
$CMD list [account...]                        # active/queued runs with exact kernel names
$CMD kill <account>/<kernel>                  # cancel exactly that run (add --dry-run to preview)
```

## Rules learned the hard way

- **Watch live logs:** `../tools/kaggle4 kernels logs -f <account>/<kernel>` (without `-f` it prints
  nothing while the run is going). For non-phandai accounts set the account's token first.
- **Max 2 concurrent GPU sessions per Kaggle account.**
- **Private kernel outputs mount only on the owner's account.** Staged Hulu-Med-4B lives in a phandai
  kernel, so jobs that read it run on phandai. `phandai/vqa-rad-craft` and
  `nguyenan301/slake-medical-vqa` are usable from any account.
- **HF Hub rate-limits anonymous Kaggle IPs (HTTP 429).** Staging sets `HF_HUB_DISABLE_XET=1`, uses
  4 threads and backs off up to 8 times.
- **T4 = fp16 + eager/sdpa attention** (no native bf16, no FlashAttention 2). A 4B+ model with long
  image contexts needs both T4s (`device_map=auto`); one 15 GB T4 runs out of memory.
- Stage datasets/models once as kernel outputs; never download per run.
