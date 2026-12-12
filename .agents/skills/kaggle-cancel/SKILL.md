---
name: kaggle-cancel
description: >-
  Cancel queued or running Kaggle kernel sessions across team accounts without
  needing kernel session IDs or manual browser clicks. Use this skill whenever
  the user or an agent needs to inspect active Kaggle runs, stop a specific
  kernel on a specific account, or clear stuck queued runs across accounts.
---

# Kaggle Cancel

High-level interface to list and stop active/queued Kaggle kernel runs across saved team accounts (`phandai`, `hcmuser`, `biefsi`, `pthnhan`). All browser/session details are encapsulated behind the wrapper script [kaggle-cancel](./scripts/kaggle-cancel).

## Golden Rule

**Always verify the exact `<account>` and `<kernel>` name before killing.**
Run `list` first so you copy the exact kernel name shown by Kaggle, then pass `<account>/<kernel>` to `kill`.

## Commands

Run the wrapper script directly (no virtualenv activation needed):

```bash
CMD="/Users/lap14502/Documents/kltn/kltn-medvqa/.agents/skills/kaggle-cancel/scripts/kaggle-cancel"
```

### 1. List active / queued runs

```bash
# All saved accounts
$CMD list

# Specific account(s)
$CMD list phandai biefsi
```

Output shows `account`, `status` (`QUEUED`, `RUNNING`, `CANCELLED`), and the exact `kernel` name.

### 2. Kill a specific kernel on a specific account (preferred)

Targets **only** the exact `<account>/<kernel>` pair(s) you specify (works for both `QUEUED` and `RUNNING` runs, and refuses to touch other runs).

```bash
# Preview first (optional)
$CMD kill phandai/kltn-sweep-medvigil-4bi-a --dry-run

# Cancel one or more specific runs
$CMD kill phandai/kltn-sweep-medvigil-4bi-a biefsi/kltn-sweep-craftcue-4bi-b
```

### 3. Clear all queued runs on an account (bulk)

Only use this when the goal is to cancel **every** `QUEUED` run on the named account(s) (does not touch `RUNNING` runs unless `--include-running` is passed):

```bash
$CMD cancel phandai
$CMD cancel --all
```

### 4. Check or add account sign-in (only if `NOT SIGNED IN`)

```bash
# Check which accounts have valid saved sessions
$CMD status

# Interactive one-time sign-in for a missing/expired account (opens Edge; user presses Cmd+Q after /work loads)
$CMD login pthnhan
```

## Verification

After `kill` or `cancel`, confirm the target run is no longer `QUEUED` or `RUNNING`:

```bash
$CMD list <account>
```
