# Reproduction results

Competitor methods rerun with the authors' own code and settings. Paper numbers are from the papers' tables
(read from the PDFs). Last updated 2026-12-14.

| Paper | Model | Benchmark | Where it ran | Status |
|---|---|---|---|---|
| SPRG | InternVL3.5-8B | MedHEval SLAKE, VQA-RAD | Kaggle T4 | done (Joint setting not run) |
| HD-AS | Qwen2.5-VL-7B-Instruct | SLAKE, VQA-RAD (yes/no) | Modal L4 (gstar) | done |
| VCD | LLaVA-1.5-7B | POPE MSCOCO | Kaggle T4 | done |
| CRAFT | Hulu-Med-4B | VQA-RAD | Modal L4 (both workspaces) | head scan in refine; select/ablate/eval pending |

PCCD and VIPER: no released code, not reproduced.

## SPRG (accuracy, %)

| Setting | Ours | Paper (Table 1) |
|---|---|---|
| SLAKE original | 73.2 | 72.9 |
| SLAKE vision-side | 73.5 | 73.4 |
| SLAKE text-side | 78.4 | 75.3 |
| VQA-RAD original | 72.5 | — |

Note: text-side uses SLAKE's ground-truth `detection.json` boxes, which may explain the +3.1.

## HD-AS (conditional flip rate, %, on the neutral-correct cohort, mean over 4 bias types; lower is better)

Neutral accuracy matches: SLAKE n=355 73.8 (paper 74.37). Head identification (`slake_identify`, 80 calibration
samples, layers 19-22, K=6) selected exactly the released heads: (20,16) (19,23) (19,17) (20,2) (19,20) (20,5).

| Run (job step) | Setting | Ours: baseline -> HD-AS | Paper |
|---|---|---|---|
| slake_t5 | Table 5, 275 held-out, alpha 0.35, n_DNC 200 (paper 201) | Top-K 38.12 -> 31.87 (+6.25); Bottom-K +0.50; Random-K 1.52 ± 1.14 | Top-K 41.79 -> 36.19 (+5.60); Bottom-K +0.25; Random-K 1.14 ± 1.51 |
| slake_t6 | Table 6, 275 held-out, alpha 0.6 | 38.12 -> 28.25 | HD-AS 33.21 (CD 38.56) |
| slake_readme | repo README command, alpha 0.65 | 38.12 -> 27.75 | (no number in README) |
| slake_t2 | Table 2, all 355, alpha 0.6 | 37.21 -> 27.10 | 51.46 -> 34.60 |
| vqarad_t9 | Table 9 / Table 6, alpha 0.6, n=251 (paper 239) | 51.49 -> 47.71 | Table 9: 75.18 -> 45.16; Table 6: HD-AS 45.40 |

The paper's vanilla CFR for the same model and data differs across its own tables: SLAKE 46.08 (Table 1),
51.46 (Table 2), 41.79 (Table 5); VQA-RAD 45.33 (Table 8), 75.18 (Table 9). Our baselines are closest to
Table 5 / Table 8. The mitigated rates match Table 6 on VQA-RAD (47.7 vs 45.4) and the Table 5 head-validity
pattern on SLAKE. Compare against Table 5/6; report the Table 2/9 gap as a paper inconsistency.

## VCD (POPE MSCOCO, 3,000 questions; mean ± std over seeds 55-59)

| Split | Decoding | Acc ours | Acc paper | F1 ours | F1 paper |
|---|---|---|---|---|---|
| random | regular | 83.31 ± 0.23 | 83.29 ± 0.35 | 81.34 ± 0.29 | 81.33 ± 0.41 |
| random | VCD (paper: beta 0.1, noise 999) | 87.81 ± 0.43 | 87.73 ± 0.40 | 87.26 ± 0.45 | 87.16 ± 0.41 |
| random | VCD (script defaults: beta 0.2, noise 500), seed 55 | 85.50 | — | 84.01 | — |
| popular | regular, seed 55 | 81.13 | 81.88 ± 0.48 | 79.27 | 80.06 ± 0.05 |
| popular | VCD, seed 55 | 84.87 | 85.38 ± 0.38 | 84.58 | 85.06 ± 0.37 |
| adversarial | regular, seed 55 | 78.67 | 78.96 ± 0.52 | 77.16 | 77.57 ± 0.57 |
| adversarial | VCD, seed 55 | 80.77 | 80.88 ± 0.33 | 81.19 | 81.33 ± 0.34 |

Popular/adversarial use one seed only (enough to check direction and size, by decision).
Raw outputs: `outputs/kaggle/kltn-vcd-full/vcd/` (local, gitignored).

## CRAFT (pending)

Same code, different intermediates: their filter kept 391 VQA-RAD train samples, ours 475 (L4, bf16, newer
libs); layer trace chose layers 11-25 + 32-35 (authors 12-22 + 32-35), giving 608 candidate heads. We run their
accelerated scan (`head_scan_vqarad_mm_fastcache_accel.py` math via `jobs/craft_headscan_ckpt.py`: coarse 60
samples -> rerank top 160 -> refine top 80 on all 475); their released heads came from the full scan. Decision:
report our own heads (no separate eval of released heads).

Coarse pass: their released heads rank (21,19) 3rd, (20,10) 5th, (20,11) 6th, (19,21) 7th, (12,8) 16th, (13,3) 32nd.
