# Competitor sweep + reproductions (started 2026-12-12)

Two tracks:
1. **Sweep:** every competitor × every main benchmark, on our main model Qwen3-VL-4B-Instruct
   (Thinking as a second pass). Kaggle 2×T4 fp16, eager attention; Colab T4 as overflow.
2. **Reproduce:** run each competitor's own code on its own model and data, and compare
   against the paper's numbers.

## Benchmarks (from literature_review/visual_text_bias/STEP4b_MEDICAL_SUMMARY.md)

| Key | Source | Notes |
|---|---|---|
| `medr2` | HF `BiTaNan/Med-R2-Bench` (test split, 22,196 QA; license "other") | Headline subset: Wrong-Q false premises; yes-bias control |
| `medvigil` | HF `jhq0709/MedVIGIL` (240 cases, 2,002 probes, CC BY-NC-SA) | Traps, ROI-masked, refusal option E |
| `echobench` | HF `Botai666/Medical_VLM_Sycophancy` (one 4.16 GB TSV, Apache-2.0) | Bias sentence in the question |
| `craft_vqarad` / `craft_slake` | Existing VQA-RAD/SLAKE mounts + CRAFT EVIDENCE template | Competitors' home turf |
| `medqa_mm` | Blocked: rebuilding needs the user's yes on the source terms | — |

Staging: one CPU kernel per benchmark downloads from HF once and writes a private kernel output
(or private dataset); GPU runs mount it. Never download inside GPU runs.

## Competitors (sweep)

| Method | Implementation | Calibration |
|---|---|---|
| vanilla | plain prompt | — |
| CRAFT | head self-only blocking (`failure_study/interventions.py`); heads from our Qwen3-VL-4B VQA-RAD replication | reuse the heads |
| HD-AS | port of MengRes/hdas-medical-vlm (drift-ranked heads, alpha scaling) | their calibration recipe on disjoint items |
| VCD | noise-image contrastive decoding (alpha = 1, beta = 0.1, as in the VCD paper) | — |
| VCD+PCCD gate | VCD where the counterfactual is only used if the vision-encoder cosine is ≥ 0.995 | — |
| SPRG | port of Henry991115/SPRG (ROI text + non-ROI visual-token scaling) to Qwen3-VL | ROI boxes from the benchmark, else MedSAM |
| VIPER | ROLE 1 / ROLE 2 prompt wrapper (verbatim from the paper) | — |
| prompt baselines | "trust the image", EchoBench negative/education prompts, CoT | — |

## Reproductions (their own setup)

| Paper | Their model | Their data | Target number | Feasible |
|---|---|---|---|---|
| CRAFT | Hulu-Med-4B, Qwen3-VL-8B, InternVL3.5-4B | VQA-RAD/SLAKE with the EVIDENCE template, 70/30 split | VQA-RAD Before Q CFR: Hulu-4B 44.6 → 14.4; Qwen3-VL-8B 16.2 → 7.5 | yes (code public, no license) |
| HD-AS | Qwen2.5-VL-7B (+ LLaVA-Med-7B) | SLAKE / VQA-RAD yes/no, 4 bias prompt types | SLAKE mean CFR 51.5 → 34.6; VQA-RAD 75.2 → 45.2 | yes (code + configs public, data rebuilt from their prompt generator) |
| SPRG | InternVL3.5-8B (code ships only this), Qwen3-VL-8B in the paper | MedHEval MM-VisHal (SLAKE + VQA-RAD close-ended) | Qwen3-VL-8B 67.6 → 70.9; InternVL3.5-8B 72.9 → 75.3 | partly (needs MedHEval split + MedSAM boxes) |
| VCD | LLaVA-1.5-7B | POPE (general domain) | — | optional, general domain |
| PCCD | Qwen2-VL-7B etc. | MIMIC-Diff-VQA (credentialed), Med-POPE (unreleased) | — | **no**: no code, gated data |
| VIPER | Qwen2.5-VL-7B and others | their own benchmark (unreleased) | — | **no**: no code or data; run on EchoBench instead |

## Work packages

| WP | Owner | Files (disjoint) |
|---|---|---|
| A: benchmark adapters + staging | codex gpt-6.2-sol | `benchmarks/*.py`, `jobs/stage_*.sh`, `tests/test_benchmarks.py` |
| B: runtime + methods | agy gemini-4-hydrogen-medium | `runtime.py`, `methods/*.py` except `methods/sprg.py`, `tests/test_methods.py` |
| C: reproductions + SPRG port | codex gpt-6.2-sol | `studies/repro/**`, `jobs/repro_*.sh`, `methods/sprg.py` |
| D: sweep driver, integration, Kaggle runs | Claude | `run.py`, `jobs/sweep.sh`, results |
