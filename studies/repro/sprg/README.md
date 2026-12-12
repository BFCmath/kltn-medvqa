# SPRG on MM-VisHal and the Qwen3-VL sweep port

Upstream is [Henry991115/SPRG at `8262fbcf7f7573df491afe27257caadaf48c2d3a`](https://github.com/Henry991115/SPRG/tree/8262fbcf7f7573df491afe27257caadaf48c2d3a), MIT. Its five files are the InternVL3.5-8B original, text-ROI and vision-ROI closed-answer entry points, an open-ended entry point and a vision masking utility. The reproduction job uses the original-format [InternVL3.5-8B checkpoint](../MODELS.md) with bundled custom code.

## Targets

Overall close-ended MM-VisHal accuracy (%), [SPRG Table 1](https://arxiv.org/html/2607.00060#S3.T1). The headline comparison in the sweep plan is original versus **text-side**.

| Model | Original | Text-side | Vision-side | Joint |
|---|---:|---:|---:|---:|
| InternVL3.5-8B | 72.9 | 75.3 | 73.4 | 74.5 |
| Qwen3-VL-8B, paper comparator | 67.6 | 70.9 | 69.0 | 69.6 |

## Available inputs and gaps

- The public [MedHEval MM-VisHal.json](https://github.com/Aofei-Chang/MedHEval/blob/7f7d980e676890ed99513f4629fd4d5af19bc8b9/benchmark_data/Visual_Misinterpretation_Hallucination/close-ended/MM-VisHal.json) contains 3,610 rows with question IDs, image names and binary or multiple-choice answers. SLAKE contributes 1,536 and VQA-RAD 2,074. Mount both upstream image releases separately. The JSON has no ROI fields.
- Upstream text injection expects per-image `detection.json`, a list of label-to-`[x,y,width,height]` mappings in image pixels. It filters labels against question terms, including a synonym map, and formats the matched boxes as context. The vision script expects the same files with optional grayscale `<image_stem>_mask.png` or `mask.png`. Its main path requires matched detections to activate a vision hook. [SLAKE](https://www.med-vqa.com/slake/) publishes organ detections and masks in its image archive. These serve as public substitute priors.
- The [paper §2.1 and author response](https://papers.miccai.org/miccai-2026/1026-Paper0077.html) describe MedSAM given candidate boxes, followed by region filtering, deduplication and anatomical labeling. The code has neither the candidate box generator nor the paper's output sidecars. TODO(verify) exact seed boxes and anatomical labels, MedSAM checkpoint and post-processing, VQA-RAD sidecars, router classifier/prompt, and the scoring code and dataset revision used in Table 1. The public VQA-RAD QA/image release does not provide the required sidecars. Exact reproduction of the overall treatment numbers is blocked.

## Runnable public-input check

`bash jobs/repro_sprg.sh` takes `MODEL_DIR`, `MM_VISHAL_JSON`, `SLAKE_IMAGES` (original `imgs/` with per-image sidecars) and `VQARAD_IMAGES`. Optional `VQARAD_DETECTIONS` supplies a root with `<image_stem>/detection.json` if those priors are obtained. The job stages symlinks, fetches the pinned eval code, and runs original and text-side generation with the released 448-pixel tiling and greedy `model.chat`. Output includes per-source ROI coverage, answers and accuracy. Without the RAD sidecars, the text-run RAD rows use the vanilla prompt. Compare the public SLAKE subset and report the all-row result with its measured coverage.

The upstream scripts cast pixels to bf16. Use a bf16-capable GPU with room for the original checkpoint. TODO(verify) the paper's GPU. To run through the offline RTX path, pass `SPRG_SOURCE` as a mounted checkout at the pinned commit, plus `WHEELS_DIR` if `shortuuid`, `timm`, `einops` or `sentencepiece` are missing. The job's scorer matches leading yes/no, leading option labels and exact option text. The released SPRG code generates answers and does not ship its Table 1 scorer, so the reported accuracies are indicative.

## Sweep port

`methods/sprg.py` implements `SPRG` against `schema.Runtime`. It prefixes ROI coordinates and area, preserving the benchmark's original user text, cue and system prompt. The paper routes Anatomy to vision, Measurement/Symptom to text, and Radiology features to both. The port applies that routing with `item.meta["question_type"]` when recognized and a deterministic keyword fallback otherwise. It uses generic region labels because `Item.roi` supplies pixel coordinates only.

The Qwen3-VL vision path maps XYXY boxes to overlapping pre-merge patches using `image_grid_thw`, respects merge-block ordering, and scales after merger LayerNorm and before projection. This covers the main and DeepStack projection paths without touching text tokens. Defaults are ROI $\alpha=1.0$ and background $\beta=0.1$, as in the released vision-side CLI. A single-image item uses its native boxes first. Multi-image items use an image-specific provider because the contract supplies one flat box list with no image index. With no usable boxes, generation uses the original prompt and activations.

Pass `SPRG(box_provider=...)` with a callable `(item, image_path) -> sequence[xyxy]` for fallback regions. The optional `MedSAMBoxProvider(model_dir, proposals)` uses native Transformers `SamModel`/`SamProcessor` from a complete [wanglab/medsam-vit-base](https://huggingface.co/wanglab/medsam-vit-base) mount. Its `proposals` callable must supply question-relevant seed boxes in original-image pixels. The provider segments the seeded regions and returns boxes around nonempty masks. It needs no remote code and does not propose or label anatomy on its own. This is a sweep fallback, independent of the paper's missing region-generation settings.
