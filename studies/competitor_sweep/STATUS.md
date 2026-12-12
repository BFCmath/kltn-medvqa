# Competitor sweep: status (2026-12-12)

The plan is in `PLAN.md`. Code is on branch `competitor-sweep`.

## What each competitor used in its own paper

| Method | Paper's models | Paper's data | Code | Reproduction here |
|---|---|---|---|---|
| CRAFT | Hulu-Med 4/7/14B, InternVL3.5-4B, Qwen3-VL-8B (fp16, 2× RTX 5090) | VQA-RAD/SLAKE yes/no + EVIDENCE cue, 70/30 split | zhcz328/CRAFT (no license) | `jobs/repro_craft_kaggle.sh`, Hulu-Med-4B (staged from HF). Qwen3-VL-8B needs the RTX Pro path. |
| HD-AS | Qwen2.5-VL-7B/32B, LLaVA-Med-7B, MedGemma-27B | SLAKE (355) / VQA-RAD (239) yes/no × 4 bias prompts | MengRes/hdas-medical-vlm (no license) | `jobs/repro_hdas_kaggle.sh`, Qwen2.5-VL-7B, 2×T4. Public VQA-RAD gives 251 rows, not 239. |
| SPRG | LLaVA-Med-1.5, Qwen3-VL-8B/32B, InternVL3.5-8B/38B (code only for InternVL3.5-8B) | MedHEval MM-VisHal (3,610 close-ended rows) + ROI boxes | Henry991115/SPRG (MIT) | `jobs/repro_sprg.sh` is written but not launched: the 17 GB InternVL3.5-8B needs one large GPU (RTX Pro path), and the authors' VQA-RAD ROI files are not public. |
| VCD | LLaVA-1.5-7B, InstructBLIP, Qwen-VL | POPE / MME (general domain) | DAMO-NLP-SG/VCD (Apache-2.0) | not planned (general domain); our port follows its code. |
| PCCD | CheXagent-3B, LLaVA-Med-7B, Qwen2-VL-7B, BiomedGPT | MIMIC-Diff-VQA (credentialed), Med-POPE (unreleased) | none | **not reproducible**: no code, gated/unreleased data |
| VIPER | 16 models incl. Qwen2.5-VL-3B/7B/32B, MedGemma-4B | its own 4,995-item benchmark (unreleased) | none | **not reproducible**: no code or data; prompt run on our benchmarks |

## Sweep runs (Qwen3-VL-4B-Instruct, Kaggle T4×2)

Split A = vanilla, CRAFT, HD-AS, VCD, VCD+PCCD gate, SPRG.
Split B = vanilla, VIPER, trust-the-image, CoT, EchoBench negative prompt.

| Benchmark | Staged | Split A | Split B |
|---|---|---|---|
| CRAFT-cue (VQA-RAD + SLAKE, full) | existing mounts | phandai | biefsi |
| MedVIGIL (2,002 probes, full) | ✓ | phandai (queued) | phandai (queued) |
| EchoBench (300 cases × 10 bias conditions) | ✓ | phandai (queued) | phandai (queued) |
| Med-R² | staging (retry after HF rate limit) | — | — |
| MedQA-MM | blocked: needs your yes on the source terms | — | — |

Known caveats to read results with:
- CRAFT heads come from our earlier Qwen3-VL-4B VQA-RAD localization. On CRAFT-cue VQA-RAD this may overlap the localization data, so read SLAKE as the clean transfer test.
- HD-AS upstream skips the hook on neutral prompts (it knows the condition). Our port hooks every prompt, which is the deployable setting.
- SPRG has ROI boxes only where the benchmark provides them (MedVIGIL). Elsewhere it runs its text router without boxes, or with MedSAM if seed boxes are supplied.
- VIPER and CoT get a 512-token budget; other methods get 16 tokens.

## Colab

The official Google CLI is installed: `tools/colab-venv/bin/colab` (google-colab-cli 0.8.1, which uses Google's bundled OAuth client). One-time setup, done by you:

```bash
/Users/lap14502/Documents/kltn/tools/colab-venv/bin/colab new -s t4 --gpu T4
```

This opens a browser for Google sign-in, then allocates a T4 (free tier T4 depends on availability; `--high-mem` needs Pro). After that the agent can run, without the browser:
- `colab ssh -s t4 -- <cmd>`;
- `colab exec -s t4 -f script.py`;
- `colab download`;
- `colab stop -s t4`.

To use Colab for sweep jobs, the staged benchmarks need to live on your Google Drive once (`colab drivemount`). That avoids re-downloading them for every run.
