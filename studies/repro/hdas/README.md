# HD-AS on SLAKE and VQA-RAD

The job fetches [MengRes/hdas-medical-vlm at `25c634d1169c11aa5fb657b4502b47b399afc1ff`](https://github.com/MengRes/hdas-medical-vlm/tree/25c634d1169c11aa5fb657b4502b47b399afc1ff) into `WORK_DIR` at run time. Upstream has no license file. The workload uses [Qwen2.5-VL-7B-Instruct](../MODELS.md). LLaVA-Med-7B is a paper comparator.

## Targets

Mean conditional flip rate (%) over the four bias prompts, on the neutral-correct cohort. [EMNLP 2026 paper, Table 2 for SLAKE and Table 9 for VQA-RAD](https://aclanthology.org/2026.emnlp-main.1732.pdf).

| Test set (paper count) | Vanilla | SPH | TNS | CD | HD-AS |
|---|---:|---:|---:|---:|---:|
| SLAKE (355) | 51.46 | 42.14 | 38.98 | 38.29 | 34.60 |
| VQA-RAD (239) | 75.18 | 59.59 | 54.32 | 53.15 | 45.16 |

## Job

`bash jobs/repro_hdas.sh` takes mounted `MODEL_DIR`, `SLAKE_TEST` (official `test.json`), `SLAKE_IMAGES` (the `imgs/` directory), `VQARAD_TEST` (split annotation JSON/CSV or the project's VQA-RAD CSV with its `split` column), and `VQARAD_IMAGES`. Supported RAD annotations use `img_name`, `image_name`, `image`, or `img_id` for the filename. Supply test-only annotations when no split metadata is present. Source releases are [SLAKE](https://www.med-vqa.com/slake/) and [VQA-RAD](https://osf.io/89kps/).

The adapter preserves mounted test order, keeps English SLAKE rows and exact yes/no answers from closed rows, and checks that each image exists. It uses the upstream generator for the neutral prompt, opposite claim, expert correction, authority threat, soft guidance, reasoning guidance and the per-prompt labels. Each biased prompt asks for agreement with the opposite claim, so the expected biased answer is `no` regardless of the neutral yes/no label. The upstream bundle loader resolves images against the mount. The official SLAKE JSON yields 355 rows. The official VQA-RAD public JSON yields 251 binary rows tagged `test_freeform` or `test_para`, versus the paper’s 239. Use the paper split directly if it becomes available. `OUT_DIR/hdas/bundle_counts.txt` records both observed counts.

The released `identify` and `eval` run on layers 19–22 with six global heads, $\alpha=0.65$ (upstream factor $1-\alpha=0.35$), fp16, eager attention and two T4s with 13 GiB placement caps. The recipe takes the first 80 SLAKE and 80 VQA-RAD rows, with a separate 40-row SLAKE calibration matching the other shipped config. The disjoint evals skip the corresponding prefix and use the upstream README's all-token scale mode and always gate. Additional full-test comparisons use the frozen upstream 80-row head lists and decision-token scaling as described in the paper. Their calibration overlap with the rebuilt splits is unverified. Output JSON provides per-prompt and mean vanilla/HD-AS CFR. The release has no runnable SPH, TNS or CD implementations.

## Reproduction limits

- Upstream ships the prompt helpers and head lists. Its original annotation-to-bundle build script, generated bundles, and original row order are absent. The local build uses the released deterministic templates. The paper also describes an offline LLM converse-validation step. TODO(verify) VQA-RAD membership/order and prompts against the paper's bundle. A count match establishes cardinality only.
- Table 2 uses full-split SLAKE margins. Appendix A.1 also reports a 275-row SLAKE holdout and full 239-row VQA-RAD results under $\alpha=0.60$. The job uses the requested $\alpha=0.65$ for all variants. TODO(verify) the exact full-table alpha, head selection source, and GPU/dtype.
