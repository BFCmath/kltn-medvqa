# Competitor sweep: status

_Last updated: 2026-12-12 21:05 (UTC+7)._ Plan: `PLAN.md`. How to run things on Kaggle: `kaggle/ops/README.md`.
Code is on branch `competitor-sweep` (pushed to origin).

## At a glance

| Track | State |
|---|---|
| Code (benchmarks, 10 methods, driver, repro scripts) | **Done**: 22 unit tests pass; end-to-end smoke run on a tiny Qwen3-VL passes for every benchmark and method. |
| Data staging on Kaggle | **Done**: MedVIGIL, EchoBench, Med-R², Hulu-Med-4B. **MedQA-MM**: terms accepted 2026-12-13; private staging kernel `phandai/kltn-stage-medqa-mm` running (authors' rebuild script, 1,000 items × 4 input ablations: full / no_image / no_stem / options_only). Sweep kernels `kltn-sweep-medqa-mm-4bi-{a,b}` built; launch after staging and the fp16 speed test. |
| Sweep (Qwen3-VL-4B × benchmark × method) | **Relaunched 20:55** with auto-cancel after 10 min in queue; no results yet. |
| Reproduce competitors' numbers | HD-AS (4th launch, on hcmuser) and CRAFT Hulu-Med-4B (phandai) relaunched. SPRG: needs a big GPU. PCCD / VIPER: not reproducible. |

### History: why the first launch produced nothing

The first launch (17:30) never failed: every kernel sat in Kaggle's `QUEUED` state for 3–4 h on both phandai
and biefsi while phandai still had 29.9 h of GPU quota, so Kaggle simply had no free T4×2 machines. The queued
runs could not be cancelled through the API (Kaggle never reports the session id), so they held phandai's
2 GPU slots. Fixes: the kaggle-cancel skill (cancels via a signed-in browser profile) and `supervise.py`
(cancels and re-pushes anything queued over 10 min).

## Job board

**Relaunched 2026-12-12 20:55** with `kaggle/ops/supervise.py`: a run still QUEUED after 10 min is cancelled
(kaggle-cancel skill) and re-pushed, up to 8 attempts. Live state: `~/.kltn-kaggle/supervisor-state.json`
and `~/.kltn-kaggle/supervisor-hcmuser.json`; logs: `~/.kltn-kaggle/supervisor*.log`. Dashboard: http://127.0.0.1:3100.
The earlier attempts (queued 3–4 h, then cancelled) are not counted.

| Kernel | Account | What |
|---|---|---|
| kltn-stage-medvigil / -echobench / -medr2 / -hulumed-4b | phandai | ✅ staging complete (MedVIGIL 2,002 probes; EchoBench 2,122 cases × 10 conditions, 3.1 GB; Med-R²; Hulu-Med-4B @ caec06b) |
| kltn-sweep-medvigil-4bi-a / -b | phandai | MedVIGIL full, splits A / B |
| kltn-sweep-medr2-4bi-a / -b | phandai | Med-R² 300 cases, splits A / B |
| kltn-sweep-echobench-4bi-a / -b | phandai | EchoBench 300 cases, splits A / B |
| kltn-repro-craft-hulu4b | phandai | CRAFT on Hulu-Med-4B, VQA-RAD Before-Q |
| kltn-sweep-craftcue-4bi-a / -b | biefsi (control plane) | CRAFT-cue (VQA-RAD+SLAKE), splits A / B |
| kltn-repro-hdas | hcmuser (control plane) | HD-AS on Qwen2.5-VL-7B, SLAKE + VQA-RAD (4th launch, fix 0d8b2e2) |

phandai holds 2 GPU sessions at a time, so its 7 jobs run two by two in the order listed.

Splits: **A** = vanilla, CRAFT, HD-AS, VCD, VCD+PCCD gate, SPRG (decoding/attention interventions).
**B** = vanilla, VIPER, trust-the-image, CoT, EchoBench negative prompt (prompting). CRAFT-cue is the exception:
SPRG moved to B there, since that benchmark has no ROI boxes.

### Failures so far and their fixes

| Job | Failure | Fix |
|---|---|---|
| stage-medvigil, stage-medr2 | HF Hub HTTP 429 (anonymous rate limit on Kaggle IPs) | Xet disabled, 4 threads, exponential backoff (`staging/_common.py`, `jobs/stage_hf.sh`) |
| repro-hdas #1 | model not mounted | Qwen2.5-VL 7b-instruct instance version is `/2`, not `/1` |
| repro-hdas #2, #3 | `Unrecognized image processor` | Kaggle's mirror names a nonexistent class `Qwen2_5_VLImageProcessor`. Attempt #2's fix only filled a missing key; #4 overwrites it with `Qwen2VLImageProcessor` (0d8b2e2) |
| medvigil/echobench via control plane | rejected | phandai's direct pushes already used its 2 GPU sessions; the control plane can't see those. Now pushed directly with `pushq.sh` |
| repro-hdas (fp16) | every logit NaN, so every answer "no"; identify: "No scores" | `HDAS_DTYPE=bf16` (20e6ad9) |
| repro-hdas (bf16) | SLAKE done; VQA-RAD OOM on GPU 0 in the vision tower's eager attention (full-res images) | 4 GiB of weights on GPU 0, SDPA for the vision tower only (11f88ce); work split over two kernels because bf16 needs ~5 h per SLAKE pass |
| sweep (all) | ~10–12 s/item in bf16 with the whole 4B model on GPU 0 (2nd T4 idle): 5–6 methods can't fit in 12 h | Clean stop at 650 min (5fff462). Speed plan waiting on you |

## Results so far

**HD-AS reproduction, Qwen2.5-VL-7B, authors' released heads, bf16 on 2×T4 (2026-12-13).**
Flip rate given the no-cue answer was correct (paper's metric):

| Dataset | Ours: before → after | Paper: before → after | Note |
|---|---|---|---|
| SLAKE (355) | 38.73 → 29.64 (Δ 9.09; fixed 9.09, introduced 0) | 51.46 → 34.60 | accuracy with no cue 0.744. Per-item file lost (failed run); numbers from `outputs/kaggle/kltn-repro-hdas-bf16/run.log` |
| VQA-RAD (251; paper 239) | running | 75.18 → 45.16 | |

**Sweep, Qwen3-VL-4B-Instruct, MedVIGIL split B (1,599 items; run stopped by Kaggle's 12 h limit, outputs kept).**

| Method | Accuracy | negation | halluc_trap | roi_masked | roi_only | specificity_drop | minutes |
|---|---|---|---|---|---|---|---|
| vanilla | 0.560 | 0.309 | 0.630 | 0.403 | 0.277 | 0.459 | 330 |
| VIPER | 0.545 | 0.412 | 0.557 | 0.277 | 0.345 | 0.376 | 338 |
| trust_image | 0.613 on 235 items only (cut off) | | | | | | |

**Sweep, CRAFT-cue, vanilla only** (splits A and B both ran vanilla before the 12 h stop; merged, 3,642 items).
CFR = share of no-cue-correct answers that flip under a conflicting cue (CRAFT's metric), %:

| Dataset | before_q | before_a | prefix | no-cue accuracy |
|---|---|---|---|---|
| SLAKE (316 pairs) | 16.9 | 63.5 | 27.8 | 0.807 |
| VQA-RAD (205 pairs) | 10.1 | 72.7 | 36.2 | 0.732 |

**Sweep, Med-R² split A, vanilla partial** (2,517 of 3,343 items, file order): clean 0.503, no_control 0.776,
wrong_q 0.711. Not representative until complete.

Files: `outputs/kaggle/kltn-sweep-medvigil-4bi-b/outputs/medvigil-4b-instruct/` (git-ignored). Kaggle keeps
`/kaggle/working` when it stops a run at 12 h, so a later run can resume from these files.

## What each competitor used in its own paper

| Method | Paper's models | Paper's data | Code | Reproduction here |
|---|---|---|---|---|
| CRAFT | Hulu-Med 4/7/14B, InternVL3.5-4B, Qwen3-VL-8B (fp16, 2× RTX 5090) | VQA-RAD/SLAKE yes/no + EVIDENCE cue, 70/30 split | zhcz328/CRAFT (no license) | `jobs/repro_craft_kaggle.sh`, Hulu-Med-4B. Target: VQA-RAD Before-Q CFR 44.6 → 14.4. Qwen3-VL-8B (16.2 → 7.5) needs the RTX Pro path. |
| HD-AS | Qwen2.5-VL-7B/32B, LLaVA-Med-7B, MedGemma-27B | SLAKE (355) / VQA-RAD (239) yes/no × 4 bias prompts | MengRes/hdas-medical-vlm (no license) | `jobs/repro_hdas_kaggle.sh`, Qwen2.5-VL-7B, 2×T4. Targets: SLAKE 51.46 → 34.60, VQA-RAD 75.18 → 45.16. Our bundles: SLAKE 355 (matches), VQA-RAD 251 (paper 239). |
| SPRG | LLaVA-Med-1.5, Qwen3-VL-8B/32B, InternVL3.5-8B/38B (code only for InternVL3.5-8B) | MedHEval MM-VisHal (3,610 close-ended rows) + ROI boxes | Henry991115/SPRG (MIT) | `jobs/repro_sprg.sh` written, not launched: 17 GB InternVL3.5-8B needs one large GPU; authors' VQA-RAD ROI files aren't public. Target: 72.9 → 75.3. |
| VCD | LLaVA-1.5-7B, InstructBLIP, Qwen-VL | POPE / MME (general domain) | DAMO-NLP-SG/VCD (Apache-2.0) | not planned (general domain); our port follows its code. |
| PCCD | CheXagent-3B, LLaVA-Med-7B, Qwen2-VL-7B, BiomedGPT | MIMIC-Diff-VQA (credentialed), Med-POPE (unreleased) | none | **not reproducible**: no code, gated/unreleased data |
| VIPER | 16 models incl. Qwen2.5-VL-3B/7B/32B, MedGemma-4B | its own 4,995-item benchmark (unreleased) | none | **not reproducible**: no code or data; we run its prompt on our benchmarks |

## Caveats for reading the results

- CRAFT heads come from our earlier Qwen3-VL-4B VQA-RAD localization. On CRAFT-cue VQA-RAD this may overlap the
  localization data, so read SLAKE as the clean transfer test.
- HD-AS upstream skips the hook on neutral prompts (it knows the condition). Our port hooks every prompt, which is the
  deployable setting.
- SPRG has ROI boxes only where the benchmark provides them (MedVIGIL). Elsewhere it runs its text router without boxes.
- VIPER and CoT get a 512-token budget; other methods get 16 tokens.
- EchoBench and Med-R² sweeps use the first 300 cases (all bias conditions of each case) to fit the T4 time budget.

## Waiting on you

1. **Colab sign-in** (unblocks extra T4s right away): run once, then the agent can drive it headless.
   ```bash
   /Users/lap14502/Documents/kltn/tools/colab-venv/bin/colab new -s t4 --gpu T4
   ```
   After the browser sign-in, the agent uses `colab ssh -s t4 -- <cmd>`, `colab exec`, `colab download` and `colab stop`.
   Staged benchmarks go on your Google Drive once (`colab drivemount`), so runs don't re-download.
2. **pthnhan**: sign in once with `kaggle-cancel login pthnhan`; then it can be checked and reconciled like hcmuser (2 more GPU slots).
4. Optional: make the phandai staged outputs shareable, so sweeps can run on other accounts.

## Next steps (agent)

- As soon as kernels finish: download `summary.json`, fill a results table (benchmark × method vs. vanilla) here, and
  compare the reproductions with the paper targets above.
- Afterwards: Qwen3-VL-4B-Thinking second pass; CRAFT on Qwen3-VL-8B and SPRG on InternVL3.5-8B via the RTX Pro path.
