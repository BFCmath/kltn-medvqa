---
name: kaggle-runs
description: Launch, watch, resume and collect KLTN Kaggle GPU runs on phandai/hcmuser/biefsi with our own tools (supervise.py + status_tui.py + kaggle-cancel), no control plane. Use for any "run X on Kaggle", "check the Kaggle runs", "launch the next session" or "why is my run stuck" request.
---

# Kaggle runs (direct, no control plane)

Full runbook: `kaggle/ops/README.md`. KCP (`../tools/kaggle-team-control-plane`, :8775) is deprecated:
never submit jobs to it. Its `.venv` is still the Python for our tools.

## 1. Build a kernel

```bash
git push origin <branch>                      # kernels clone the branch at run time
python3 tools/make_kernel.py <job> --ref <branch> --name <kernel> --machine-shape NvidiaTeslaT4 \
  [--kernel-source <acct>/<staged-kernel>] [--dataset <owner>/<slug>] [--env K=V]   # --accelerator cpu for staging
```
The account in the metadata id doesn't matter; the supervisor rewrites it per push.

## 2. Launch with auto-cancel (one supervisor per group of jobs)

```bash
PY=../tools/kaggle-team-control-plane/.venv/bin/python
KLTN_SUPERVISOR_STATE=~/.kltn-kaggle/supervisor-<name>.json \
  $PY -u kaggle/ops/supervise.py [--reset] <acct>/<kernel> ... 2>&1 | tee -a ~/.kltn-kaggle/supervisor-<name>.log
```
Run it in the background. It re-pushes runs stuck QUEUED > 10 min, caps 2 GPU runs per account,
downloads small outputs to `outputs/kaggle/<kernel>/` (never `kltn-stage-*`; `--no-download` to skip).
Don't run two supervisors that push to the same account.

## 3. Watch

```bash
python3 kaggle/ops/status_tui.py --once                      # all supervised jobs, local files only
../tools/kaggle4 kernels logs -f <acct>/<kernel> | tr '\r' '\n' | tail   # live log (phandai creds)
```
Other accounts: same command with the account's token in `KAGGLE_API_TOKEN` (see README "Accounts");
never echo the token.

## 4. Cancel

```bash
.agents/skills/kaggle-cancel/scripts/kaggle-cancel kill <acct>/<kernel>
```
Stop only runs you launched. If the supervisor for that job is still running, stop it first.

## 5. Resume across 12 h sessions

- Jobs keep state under `/kaggle/working/<name>/` with a `STAGES` file and skip finished stages.
- A **completed** run's output can be mounted as `--kernel-source <acct>/<kernel>` (owner's account only).
- A **failed/cancelled** run's output is NOT mountable: download it, then
  `../tools/kaggle4 datasets create -p <dir> --dir-mode zip` (private; later versions with
  `datasets version`) and mount it with `--dataset`.

## Rules

- Max 2 GPU sessions per account; 12 h per session; T4 = fp16, no FlashAttention 2.
- Private kernel outputs mount only on the owner's account.
- Stage models/data once (`kltn-stage-*` kernels); never download per run; never download staging
  outputs to the Mac.
- Keep every kernel and dataset private. Never print or commit tokens or `credentials.env` values.
- pthnhan is not used.
