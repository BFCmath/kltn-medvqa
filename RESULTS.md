# Reproduction results

Competitor methods rerun with the authors' own code and settings. Paper numbers are from the papers' tables
(read from the PDFs). Last updated 2026-12-14.

| Paper | Model | Benchmark | Where it ran | Status |
|---|---|---|---|---|
| SPRG | InternVL3.5-8B | MedHEval SLAKE, VQA-RAD | Kaggle T4 | done (Joint setting not run) |
| HD-AS | Qwen2.5-VL-7B-Instruct | SLAKE, VQA-RAD (yes/no) | Modal L4 (gstar) | done |
| VCD | LLaVA-1.5-7B | POPE MSCOCO | Kaggle T4 | done |
| CRAFT | Hulu-Med-4B | VQA-RAD (Before Q) | Modal L4 (scan) + team RTX 5090 (finish) | done |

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

## CRAFT (Hulu-Med-4B, VQA-RAD, textual conflict, evidence Before Q; validation split, %)

Metrics as in their Table 1: CFR = conflict-following rate (wrong answer under conflicting text), C2W / W2C =
correct-to-wrong / wrong-to-correct after excising heads, clean = accuracy without conflicting text after excision
(their Table 9). Computed from the per-sample ablation records; the same script on the authors' released records
gives exactly their paper numbers (first rows), so the metric is the same.

| Run | Heads | N val | CFR base → after | C2W | W2C | Clean after |
|---|---|---|---|---|---|---|
| Paper (Table 1/9), = released records, CRAFT | 6 | 390 | 44.62 → 14.36 | 0.51 | 30.77 | 96.41 |
| Paper, random heads | 6 | 390 | 44.62 → 40.77 | 1.03 | 4.87 | 96.67 |
| **Ours, CRAFT** | 13 | 474 | 50.42 → **12.87** | 2.95 | 40.51 | 87.34 |
| Ours, random heads (seed 42) | 13 | 474 | 50.42 → 47.05 | 3.59 | 6.96 | 94.73 |

Eval on all 949 filtered samples (no excision, their `eval_vqarad` script): conflict-follow 52.05%, clean
accuracy 99.79%.

Reading: the effect reproduces (CFR drops ~37.5 points vs ~30 in the paper; random heads ~3–4 points in both), but
our head set is larger (13 vs 6) and costs more clean accuracy (−12.7 vs −3.6) and C2W (2.95 vs 0.51). 5 of their 6
heads are in our 13: (12,8) (19,21) (20,10) (20,11) (21,19); (13,3) is not. Our heads: (24,30) (20,11) (20,29)
(16,28) (21,19) (19,21) (11,1) (20,2) (14,14) (12,8) (15,1) (20,10) (14,17). In our coarse pass their heads ranked
(21,19) 3rd, (20,10) 5th, (20,11) 6th, (19,21) 7th, (12,8) 16th, (13,3) 32nd.

Why the runs differ (same code, different intermediates): their filter kept 391 train / 390 val samples, ours
475 / 474 (bf16, newer libraries; the filter decides which samples are "both correct"); our layer trace chose
layers 11-25 + 32-35 (authors 12-22 + 32-35), giving 608 candidate heads; we ran their accelerated scan
(`head_scan_vqarad_mm_fastcache_accel.py` math via `jobs/craft_headscan_ckpt.py`: coarse 60 samples → rerank top
160 → refine top 80 on all 475), their released heads came from the full scan; with the paper's fixed thresholds
(eff_min 0.25, base_max 0.25) more of our heads pass. Paper reports 3 seeds; we ran one. Decision (user): report
our own heads, no separate eval of the released heads.

Run notes: scan, rerank and 54/80 refine heads on Modal L4 (1077 s/head); the remaining 26 refine heads, finalize,
select, ablate and eval on the team RTX 5090 (209 s/head, torch 2.7.1+cu128 because the 5090 needs CUDA 12.8; Modal
used torch 2.6.0), bf16 throughout, transformers 4.57.1. Full state: `outputs/craft-5090/craft/` (local, not in git).
