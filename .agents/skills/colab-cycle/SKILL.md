---
name: colab-cycle
description: >-
  Run KLTN GPU jobs (jobs/<job>.sh) on free Google Colab T4s across the saved team Google accounts
  (acc1/acc2/acc3), and manage those accounts: status, launch, watch, collect, resume, stop. Use for any
  "run X on Colab", "check the Colab runs", "collect the Colab results" or Colab account/session request.
---

# Colab runs

Two tools, both run from the repo root:

```bash
CMD=.agents/skills/colab-cycle/scripts/colab-cycle      # accounts + raw colab CLI (tools/colab_cycle.py)
JOB="../tools/colab-venv/bin/python tools/colab_job.py"  # run jobs/<job>.sh like a Kaggle kernel
```

Accounts: `acc1`, `acc2`, `acc3` (Google accounts; emails are in `~/.kltn-colab/accounts/<acc>/`, never write
them into the repo: it is public). Tokens live only in `~/.kltn-colab/` (0600).

## What a free Colab VM gives (measured 2026-12-14)

- GPU: **T4 only** (16 GB, no native bf16: use fp16). `--gpu L4` is rejected on the free tier.
- 12 GB RAM, 2 CPUs, ~113 GB disk, Python 3.13. Preinstalled torch 2.14 / transformers 5.x are too new for our
  jobs, so `colab_job.py` installs the Modal image pins (torch 2.6, transformers 4.57.1, ...) first (~2 min).
- Hugging Face downloads ~110 MB/s (a 7B model in ~2.5 min), so pulling public models per run is fine here.
- The VM is ephemeral (free tier: up to ~12 h, can end earlier). Nothing survives it except what you collect.
- `/kaggle/input` is a read-only disk on Colab; `colab_job.py` bind-mounts a writable dir over it.

## Run a job

```bash
git push origin craft-repro                       # the VM clones the branch
$JOB launch --job <job> --name <run> [--account accN] [--ref craft-repro] \
    [--hf <input>=<owner/repo>[@rev]]  [--upload <input>=/local/dir]  [--env K=V] [--resume]
$JOB status <run>          # last log lines + EXIT=<code> or EXIT=running
$JOB collect <run>         # /kaggle/working -> outputs/colab/<run>/working (state + outputs + run.log)
$JOB stop <run>            # always stop when done: idle VMs burn the account's free GPU time
```

- Without `--account` it picks an idle, logged-in account not already running one of our jobs.
- Inputs land in `/kaggle/input/<input>`; jobs find them with `find /kaggle/input ...` as on Kaggle/Modal.
  `--hf` for public models/datasets; `--upload` for small local folders (tarred over the tunnel: keep it small).
- `OUT_DIR=/kaggle/working/outputs`, `WORK_DIR=/tmp/kltn/work`; `outputs/EXIT` is written when the job ends.
- Resume after the VM dies: `collect` regularly while it runs, then `launch ... --resume` uploads the last
  collected `/kaggle/working` first; our jobs skip steps already in their STATE dir.
- Job → account map: `~/.kltn-colab/jobs.json`.

Watch in the background with a single until-loop (not a Monitor), collecting every ~30 min:

```bash
until $JOB status <run> | grep -q 'EXIT=[0-9]'; do sleep 1800; $JOB collect <run> >/dev/null; done; $JOB collect <run>
```

## Accounts and raw sessions (colab-cycle)

```bash
$CMD status                     # auth, compute units, active sessions per account
$CMD list                       # active sessions on all accounts
$CMD run --gpu T4 script.py     # one-shot script on a fresh VM, auto-cycles accounts (short jobs only)
$CMD use acc1 new --gpu T4 -s <name>
$CMD use acc1 exec -s <name> -f code.py --timeout 0     # exec takes a file (or stdin), not inline code
$CMD use acc1 upload -s <name> <local> <remote>;  $CMD use acc1 download -s <name> <remote> <local>
$CMD stop acc1 <name>           # one session;  $CMD stop acc1  (all on acc1);  $CMD stop --all-accounts
$CMD login accN / remove accN   # (re)authenticate or drop an account
```

## Rules

- Stop only sessions we started (`$CMD list` first). Stop finished runs immediately.
- The CLI tunnel sometimes times out (ReadTimeout); `colab_job.py` retries, raw `$CMD use` calls do not.
- Kaggle is at its weekly cap and Modal credit is limited ($30/month per workspace): prefer Colab for T4-sized
  jobs, Modal (L4, bf16) for jobs that need bf16 or more than ~12 h unattended.
