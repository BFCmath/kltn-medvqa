# Competitor sweep: status

_Last updated: 2026-12-12 20:00 (UTC+7)._ Plan: `PLAN.md`. How to run things on Kaggle: `kaggle/ops/README.md`.
Code is on branch `competitor-sweep` (pushed to origin).

## At a glance

| Track | State |
|---|---|
| Code (benchmarks, 10 methods, driver, repro scripts) | **Done**: 22 unit tests pass; end-to-end smoke run on a tiny Qwen3-VL passes for every benchmark and method. |
| Data staging on Kaggle | **Done**: MedVIGIL, EchoBench, Med-R², Hulu-Med-4B. MedQA-MM blocked (needs your yes on its source terms). |
| Sweep (Qwen3-VL-4B × benchmark × method) | **Waiting for GPUs**: no results yet. Kaggle's T4 queue has held every kernel for 2.5 h+ on both accounts (see below). |
| Reproduce competitors' numbers | HD-AS: 3 failed launches, each fixed; 4th queued. CRAFT (Hulu-Med-4B): queued. SPRG: needs a big GPU. PCCD / VIPER: not reproducible. |

### Why there are no numbers yet

The kernels are not failing: they sit in Kaggle's `QUEUED` state. On phandai, `kltn-sweep-craftcue-4bi-a` and
`kltn-sweep-medvigil-4bi-a` have been queued since ~17:30. The control plane flags biefsi's
`kltn-sweep-craftcue-4bi-b` as `stuck_in_queue` (150 min). phandai still has 29.9 h of its 30 h weekly GPU quota, so
quota is not the cause; Kaggle has no free T4×2 machines. Because those two queued kernels hold phandai's 2 GPU
session slots, the other seven kernels can't be pushed yet either. The way out is more GPU capacity:
Colab T4 (one sign-in from you, see bottom), or the other Kaggle accounts once you reconcile them in the control plane.

## Job board

Status as of 20:00. Owner is phandai unless noted. "pending push" = waiting for one of phandai's 2 GPU slots
(`kaggle/ops/pushq.sh` retries every 5 min).

| Kernel | What | Status |
|---|---|---|
| kltn-stage-medvigil | stage MedVIGIL (2,002 probes) | ✅ complete |
| kltn-stage-echobench | stage EchoBench (2,122 cases × 10 bias conditions; 21,220 items, 3.1 GB) | ✅ complete |
| kltn-stage-medr2 | stage Med-R² | ✅ complete (after HF 429 fix) |
| kltn-stage-hulumed-4b | stage Hulu-Med-4B @ caec06b | ✅ complete |
| kltn-sweep-craftcue-4bi-a | CRAFT-cue (VQA-RAD+SLAKE), split A | ⏳ queued at Kaggle |
| kltn-sweep-craftcue-4bi-b | CRAFT-cue, split B (biefsi, control plane) | ⏳ queued at Kaggle |
| kltn-sweep-medvigil-4bi-a | MedVIGIL full, split A | ⏳ queued at Kaggle |
| kltn-sweep-medvigil-4bi-b | MedVIGIL full, split B | pending push |
| kltn-sweep-echobench-4bi-a / -b | EchoBench 300 cases, splits A / B | pending push |
| kltn-sweep-medr2-4bi-a / -b | Med-R² 300 cases, splits A / B | pending push |
| kltn-repro-hdas | HD-AS on Qwen2.5-VL-7B, SLAKE + VQA-RAD | pending push (4th attempt, fix 0d8b2e2) |
| kltn-repro-craft-hulu4b | CRAFT on Hulu-Med-4B, VQA-RAD Before-Q | pending push |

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
2. **Control-plane reconciliation** for hcmuser and pthnhan (a human gate in the control plane UI). This adds 4 more GPU slots.
3. **MedQA-MM source terms**: yes/no to stage it (private Kaggle only).
4. Optional: make the phandai staged outputs shareable, so sweeps can run on other accounts.

## Next steps (agent)

- As soon as kernels finish: download `summary.json`, fill a results table (benchmark × method vs. vanilla) here, and
  compare the reproductions with the paper targets above.
- Afterwards: Qwen3-VL-4B-Thinking second pass; CRAFT on Qwen3-VL-8B and SPRG on InternVL3.5-8B via the RTX Pro path.
