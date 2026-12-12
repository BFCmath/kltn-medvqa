# Kaggle runbook: competitor sweep and reproductions

Everything here runs from the repo root (`kltn-medvqa/`) on branch `competitor-sweep`.
Kaggle kernels clone this repo at that branch at run time, so **push code before pushing a kernel**.

## Pieces

| File | What it does |
|---|---|
| `kaggle/runner/main.py.tmpl` | Kernel entry point: clones the repo at `REF`, installs `requirements-kaggle.txt`, runs `bash jobs/<job>.sh` with `OUT_DIR`, `WORK_DIR`, `HF_HOME` and the job's env. |
| `tools/make_kernel.py` | Writes one kernel folder into `kaggle/experiments/<name>/` (git-ignored). |
| `kaggle/ops/build_kernels.sh` | **The record of every kernel we launched**: regenerates all folders with the exact models, datasets, env and splits. |
| `kaggle/ops/pushq.sh <name>...` | Pushes kernels in order; when the account is at Kaggle's 2-GPU-session limit it retries every 5 min. |
| `kaggle/ops/watch.sh <name>...` | Blocks until one named kernel (or a control-plane `kltn-*` job) finishes; prints `k:<name>=<status>`. Remembers what it already reported in `~/.kltn-kaggle/seen.txt`. |
| `../tools/kaggle4` | Kaggle CLI forced onto IPv4 (this network's IPv6 route hangs). |
| `../tools/kaggle-team-control-plane` | Multi-account scheduler (`KCP_FORCE_IPV4=1 ../tools/kcp-start.sh`, API on 127.0.0.1:8775). Used for the second account (biefsi). |

## Typical loop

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
