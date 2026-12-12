# Competitor sweep: status

_Last updated: 2026-12-12 21:05 (UTC+7)._ Plan: `PLAN.md`. How to run things on Kaggle: `kaggle/ops/README.md`.
Code is on branch `competitor-sweep` (pushed to origin).

## At a glance

| Track | State |
|---|---|
| Code (benchmarks, 10 methods, driver, repro scripts) | **Done**: 22 unit tests pass; end-to-end smoke run on a tiny Qwen3-VL passes for every benchmark and method. |
| Data staging on Kaggle | **Done**: MedVIGIL, EchoBench, Med-R², Hulu-Med-4B. MedQA-MM blocked (needs your yes on its source terms). |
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
3. **MedQA-MM source terms**: yes/no to stage it (private Kaggle only).
4. Optional: make the phandai staged outputs shareable, so sweeps can run on other accounts.

## Next steps (agent)

- As soon as kernels finish: download `summary.json`, fill a results table (benchmark × method vs. vanilla) here, and
  compare the reproductions with the paper targets above.
- Afterwards: Qwen3-VL-4B-Thinking second pass; CRAFT on Qwen3-VL-8B and SPRG on InternVL3.5-8B via the RTX Pro path.
