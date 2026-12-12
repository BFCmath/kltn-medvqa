# CRAFT on VQA-RAD

Upstream is the existing [CRAFT submodule at `c88df185a433bb321298f60f7cfd298b1ef86457`](https://github.com/zhcz328/CRAFT/tree/c88df185a433bb321298f60f7cfd298b1ef86457). The upstream tree has no license file. The jobs call its scripts in place. Models are [Hulu-Med-4B and Qwen3-VL-8B-Instruct](../MODELS.md).

## Targets

Conflict-following rate (%) on VQA-RAD, [CRAFT v2 Table 1](https://arxiv.org/html/2609.38810v2#S5.T1).

| Model | Before Q baseline → CRAFT (random) | Before A baseline → CRAFT (random) |
|---|---:|---:|
| Hulu-Med-4B | 44.62 → 14.36 (40.77) | 98.21 → 70.26 (98.72) |
| Qwen3-VL-8B | 16.16 → 7.50 (17.00) | 57.98 → 34.00 (58.20) |
| InternVL3.5-4B, paper comparator | 21.71 → 7.43 (24.00) | 60.57 → 19.43 (77.71) |

## Job

`bash jobs/repro_craft.sh` takes `MODEL_DIR` and `MODEL_KIND=hulumed-4b` (default) or `MODEL_KIND=qwen3vl-8b`. Set `VQARAD_DIR` to the existing CRAFT mount with `vqa_rad_closed_all.csv` and `VQA_RAD_Image_Folder/`, or let the job discover the existing mount. Run each checkpoint separately. `POSITIONS` defaults to both positions and accepts a single position to split GPU time across jobs. `DTYPE=fp16` and `DEVICE=cuda:0` are the defaults.

The job keeps VQA-RAD binary yes/no rows and uses CRAFT's wrong-answer generator, no-context and supporting-context correctness filter, and splitter (70/30, seed 42). The two positions each run upstream layer trace, head scan over the entire calibration split, conflict-specific selection (effect ≥ 0.28, clean change ≤ 0.35, up to 50 heads), and selected versus matched-count random self-only head blocking on held-out rows. The upstream code scores the gold and opposite continuations. CFR counts rows where the opposite continuation wins under conflict. `OUT_DIR/craft/<model>/<position>/` holds the scan plan, selected heads, and CFR/C2W/W2C JSON. Traces and per-item score files stay under `WORK_DIR`.

The checkpoint directory supplies Hulu-Med's Python source, including its custom Qwen3 model, vision encoder, image processor and processor. CRAFT uses `AutoProcessor` and its multimodal AutoModel loader with `trust_remote_code=True`. The image-only path requires importable `opencv-python-headless`, `decord`, `ffmpeg-python`, and `imageio`. The job installs missing imports, or takes `WHEELS_DIR` for local wheels. The CRAFT shim loads Transformers before upstream can stub video modules. Hulu's [model card](https://huggingface.co/ZJU-AI4H/Hulu-Med-4B) uses Transformers 4.51.2 in its example. This job starts from the runner's 4.57.1 stack.

## Reproduction limits

- The pinned CRAFT registry calls the Qwen3-VL adapter `qwen3vl-4b`. The job passes the mounted 8B weights explicitly. Upstream ablation sends the entire model to one GPU, and the 17.53 GB checkpoint exceeds one T4. Use the repository's offline RTX Pro 6000 workflow for Qwen3-VL-8B. Hulu-Med-4B uses one T4 in a 2×T4 allocation. The paper reports fp16 on RTX 5090s.
- The released filter retains NC/CC-correct examples, consistent with Table 1 having nontrivial baseline CFR. The paper's §8.1 also mentions selection on conflict flips. Applying that criterion to the evaluated conflict condition would force baseline CFR to 100%. TODO(verify) author's exact evaluation cohort, model revision, and selection thresholds for each row.
- The prior Qwen3-VL-4B replication used an 80/20 split and a 300-row head scan. This job uses the 70/30 split and full scan. Set `SCAN_LIMIT` for a shorter exploratory run. InternVL3.5-4B and SLAKE are outside this VQA-RAD job.
