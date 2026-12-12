# Kaggle runbook: competitor sweep and reproductions

Everything here runs from the repo root (`kltn-medvqa/`) on branch `competitor-sweep`.
Kaggle kernels clone this repo at that branch at run time, so **push code before pushing a kernel**.

## Pieces

| File | What it does |
|---|---|
| `kaggle/runner/main.py.tmpl` | Kernel entry point: clones the repo at `REF`, installs `requirements-kaggle.txt`, runs `bash jobs/<job>.sh` with `OUT_DIR`, `WORK_DIR`, `HF_HOME` and the job's env. |
| `tools/make_kernel.py` | Writes one kernel folder into `kaggle/experiments/<name>/` (git-ignored). |
| `kaggle/ops/build_kernels.sh` | **The record of every kernel we launched**: regenerates all folders with the exact models, datasets, env and splits. |
| **`kaggle/ops/supervise.py <account>/<kernel>...`** | **Preferred launcher.** Pushes each job (phandai directly, other accounts through the control plane), cancels any run still `QUEUED` after `--queue-timeout-min` (default 10) and re-pushes it (up to `--max-attempts` 8), downloads outputs when it finishes. State: `~/.kltn-kaggle/supervisor-state.json` (override with `KLTN_SUPERVISOR_STATE`; use a separate file per concurrent instance). Log: `~/.kltn-kaggle/supervisor*.log`. |
| **`kaggle/ops/status_tui.py`** | Live terminal view of every supervised job, like `watch -n 1 nvidia-smi`: GPU slots per account, state, time in state, attempts, recent events. Reads only local state/log files (no Kaggle API calls). `python3 kaggle/ops/status_tui.py` (`-n 5` to slow down, `--once` to print once). |
| `.agents/skills/kaggle-cancel/` | Skill that cancels queued/running Kaggle runs on any signed-in account (see below). |
| `kaggle/ops/kaggle_browser.py` | Implementation behind the skill: one persistent Edge profile per account in `~/.kltn-kaggle/browser-profiles/<account>` (outside the repo). |
| `kaggle/ops/kaggle_sessions.py` | API-only attempt at finding run ids; the lookup is blocked for API tokens (documented in the file). Superseded by the skill. |
| `kaggle/ops/pushq.sh <name>...` | Older: pushes phandai kernels in order, retrying every 5 min at the 2-GPU-session limit. |
| `kaggle/ops/watch.sh <name>...` | Older: blocks until one named kernel (or a control-plane `kltn-*` job) finishes. State in `~/.kltn-kaggle/seen.txt`. |
| `../tools/kaggle4` | Kaggle CLI forced onto IPv4 (this network's IPv6 route hangs). |
| `../tools/kaggle-team-control-plane` | Multi-account scheduler: `KCP_FORCE_IPV4=1 ../tools/kcp-start.sh` starts the API on **http://127.0.0.1:8775** and the dashboard on **http://127.0.0.1:3100**. |

## Launching with auto-cancel (current way)

```bash
PY=../tools/kaggle-team-control-plane/.venv/bin/python
$PY -u kaggle/ops/supervise.py phandai/kltn-sweep-medr2-4bi-a biefsi/kltn-sweep-craftcue-4bi-a \
   2>&1 | tee -a ~/.kltn-kaggle/supervisor.log
```

Which account can run what:
- Jobs that mount **phandai's private staged outputs** (MedVIGIL, EchoBench, Med-R², Hulu-Med-4B) run only on **phandai**.
- Jobs on public mounts (CRAFT-cue sweeps, HD-AS repro) can run on any account (biefsi, hcmuser, ...).
- Don't put phandai jobs through the control plane while the supervisor pushes phandai directly. The
  control plane can't see direct pushes, so the two would collide on the 2-GPU-session limit.

## Cancelling runs: the kaggle-cancel skill

Kaggle's public API can cancel a run but never reports the session id it needs. The skill reads the
active-runs panel through a signed-in browser profile per account instead.

```bash
CMD=.agents/skills/kaggle-cancel/scripts/kaggle-cancel
$CMD status                                   # which accounts have a valid saved sign-in
$CMD list [account...]                        # active/queued runs with exact kernel names
$CMD kill phandai/kltn-sweep-medvigil-4bi-a   # cancel exactly that run (add --dry-run to preview)
$CMD cancel --all                             # cancel every QUEUED run on all signed-in accounts
$CMD login pthnhan                            # one-time sign-in, done by the account owner
```

Signed in as of 2026-12-12: phandai, hcmuser, biefsi. pthnhan is not signed in yet.

## Control plane "blocked" accounts (remote reconciliation)

After a job whose remote state the control plane couldn't confirm, it marks the account
`remote_reconciliation_required` ("blocked" on the dashboard) and schedules nothing there until someone
confirms what's really running on Kaggle. With the skill this is a two-step check:

```bash
.agents/skills/kaggle-cancel/scripts/kaggle-cancel list hcmuser    # must show no unknown active runs
curl -s -X POST 127.0.0.1:8775/api/accounts/<account_id>/reconcile -H 'Content-Type: application/json' \
  -d '{"confirmed": true, "note": "Verified with kaggle-cancel list: no active sessions."}'
```

Only reconcile after that check, and never for an account the skill can't sign in to (pthnhan today).
hcmuser was reconciled this way on 2026-12-12. phandai is left blocked on purpose while the supervisor pushes it directly.

## Manual loop (older)

```bash
git push origin competitor-sweep                       # kernels clone the pushed branch
kaggle/ops/build_kernels.sh                            # (re)generate kernel folders
kaggle/ops/pushq.sh kltn-sweep-medr2-4bi-a kltn-sweep-medr2-4bi-b
kaggle/ops/watch.sh kltn-sweep-medr2-4bi-a kltn-sweep-medr2-4bi-b
../tools/kaggle4 kernels output phandai/kltn-sweep-medr2-4bi-a -p results/kaggle/kltn-sweep-medr2-4bi-a
```

Each sweep kernel writes `outputs/<bench>-<model variation>/<method>.jsonl` (one row per item, resumable),
`outputs/<bench>-<model variation>/summary.json` (metrics per method, with C2W/W2C vs vanilla) and
`outputs/run.log`.

## Rules learned the hard way

- **After cancelling a control-plane job by hand, clear its "may still be running" flag**, or the
  next push to that account fails with `HTTP 409 Conflict`. Check with `kaggle-cancel list <acct>`, then
  `curl -X POST http://127.0.0.1:8775/api/jobs/<job_id>/remote-verify -d '{}'` (it asks Kaggle itself).
- **Watch live logs:** control-plane jobs via `GET /api/jobs/<id>/remote-log`; phandai runs via
  `../tools/kaggle4 kernels logs -f phandai/<kernel>` (without `-f` it prints nothing while running).
- **HD-AS's Qwen2.5-VL-7B gives all-NaN logits in fp16 on T4**; the repro kernel sets `HDAS_DTYPE=bf16`.
- **Max 2 concurrent GPU sessions per Kaggle account.** `pushq.sh` handles it. The control plane
  does not see kernels pushed directly, so don't submit control-plane jobs for phandai while
  `pushq.sh` is pushing to phandai.
- **Private kernel outputs mount only on the owner's account.** Staged MedVIGIL / EchoBench / Med-R² /
  Hulu-Med live in phandai kernels, so the sweeps that read them run on phandai.
  `phandai/vqa-rad-craft` and `nguyenan301/slake-medical-vqa` are usable from any account.
- **Model instance versions matter:** Qwen2.5-VL 7b-instruct is `/2` (`/1` doesn't mount);
  Qwen3-VL 4b/8b are `/1`.
- **Kaggle's Qwen2.5-VL-7B mirror** names `Qwen2_5_VLImageProcessor` in `preprocessor_config.json`,
  a class transformers doesn't have. `jobs/repro_hdas_kaggle.sh` patches a symlinked copy.
- **HF Hub rate-limits anonymous Kaggle IPs (HTTP 429).** Staging sets `HF_HUB_DISABLE_XET=1`, uses
  4 threads and backs off up to 8 times.
- **T4 = fp16 + eager attention** (no bf16, no FlashAttention 2).
- Stage datasets/models once as kernel outputs; never download per run.
