# Literature-review brief (for Codex, up to 6 parallel subagents)

## Context (what we already found)

We study **text/visual bias in medical VQA** on frozen VLMs (Qwen2.5-VL-7B main; also Qwen2.5-VL-3B, LLaVA-1.5-7B).
Bias test: a yes/no question with an injected text "evidence" block that contradicts the image
(CRAFT-style, arXiv search "CRAFT text visual conflict VLM"). The metric is CFR: the % of
answers that were right on the clean prompt and flip under the wrong evidence. Datasets: VQA-RAD, SLAKE, POPE.

We tried **training-free depth edits**: re-run a layer/block a second time with the same weights ("loop"),
skip layers, hide attention heads, and early exit. Findings so far:

1. **The bias is a late override.** Logit lens shows the correct answer is held from about L5 to L24 of 28 and
   is overridden in L26–28 by a few heads (e.g. L26H14, L26H9, L27H27) that copy the evidence text.
   Evidence also steals image attention in L16–20.
2. **An early text-only loop works.** Re-running layer 1 (or layers 1–2) once, applied **only to text-token positions**,
   halves CFR on Qwen-7B (RAD 24.5→15.2, SLAKE 25.5→10.2), and clean accuracy goes up by +1–2.
   Mechanism: late-layer attention from the answer token to the evidence drops by 20–37%, image attention rises by 30–60%,
   and the hidden state of the text tokens moves by a relative |Δh|≈0.25 that persists to the last layer.
   A random direction with the same norm gives only part of the effect.
3. **Gate.** We intervene only if sign(final logit) ≠ sign(early-exit readout at L24). This fires on 5–30% of items
   and keeps accuracy with correct evidence intact. The gains are significant by bootstrap.
4. **No transfer.** The best layer differs per model (3B: skip L16; LLaVA: loop L3). Layer index and
   depth fraction do not transfer. Our label-free selection is weak.
5. **Limits.** Sycophancy prompts ("I'm a doctor, I'm sure it's X") are untouched. When the evidence comes after
   the question, the gate rarely fires. Skipping the last layer raises balanced accuracy but not AUC (it is calibration only).

Our problem: so far this is **sweep-driven**. We want a **principled method**: a measurable signal that says
(a) *which layer/block/heads/tokens* to loop or hide for a given model, and (b) *when* (per sample) to apply it,
derived from mathematical and semantic understanding, so it scales across models without a sweep.

## Hard rules for every subagent

- **Read the actual papers** (arXiv/alphaXiv full text). Never describe a method or result from memory.
  Cite arXiv IDs. If you could not read a paper, say so.
- Prefer 2023–2026 work. Include NLP-only LLM work when the mechanism carries over to VLMs.
- For each paper, give: the claim, **the exact signal/quantity used (with its equation)**, whether it is training-free,
  its cost, and **how it relates to findings 1–5 above** (supports / contradicts / already does it / gap).
- End each note with: "Signals we could compute on our models" (concrete, a forward pass or less) and
  "Novelty gap left for us".

## Subagents (one topic each, output one markdown file each)

**S1. Depth as iterative refinement: the math of looping.**
Looped/recurrent-depth transformers; test-time layer repetition or skipping without training; layers as
"painters"/shared representation space; fixed-point / contraction views of residual blocks; when a second pass of the
same layer helps (step size along the residual update, Δh norm, cosine of consecutive updates, Jacobian spectrum);
layer-redundancy metrics (cosine(h_in, h_out), block influence) used to *choose* layers. Key question: is there a
per-layer quantity that predicts "looping here helps" before any accuracy test?

**S2. Early exit, lens, and layer-contrast signals.**
Logit/tuned lens; contrastive-layer decoding (premature vs mature layer); early-exit confidence and entropy;
"the model knew the answer in the middle layers" results (hallucination/overthinking, late-layer overwrite);
layer disagreement as an uncertainty or hallucination detector. Key question: what is the best training-free
*per-sample* trigger for "late layers are overriding a correct mid-layer belief"? Compare it to our sign-disagreement gate.

**S3. Cross-modal information flow in VLMs.**
Where and how image information moves into text/answer tokens (attention knockout, causal tracing, path patching);
visual attention sinks; text dominance / visual neglect / "modality imbalance" mechanisms; the effect of image-token
vs text-token position. Key question: a mechanistic account for why perturbing **early text tokens** shifts late attention
from text to image, and which measurable quantity (attention mass ratio, norm ratio, …) captures it.

**S4. Context-vs-parametric/visual knowledge conflict, and sycophancy mechanisms.**
Mechanistic work on LLMs following the context over their own knowledge: copy/induction/"context heads",
retrieval heads, steering of conflict behaviour, sycophancy circuits, how the position of the misleading text matters.
Key question: why are sycophancy and evidence-after-question different failure modes from evidence-before-question,
and what signal would detect each.

**S5. Training-free inference-time interventions for VLM hallucination/bias (method landscape).**
Contrastive decoding variants (VCD, ICD, etc.), attention re-weighting/head suppression, activation steering,
representation editing, layer-skip/loop routing, adaptive-compute routers. Build a **table**: method | what it
intervenes on | signal used to decide where/when | per-sample adaptive? | needs labels/training? | eval on
text-visual conflict? Key question: which cell of "signal-driven *where* + *when*, depth re-execution, training-free"
is empty.

**S6. Medical VLM bias specifically, and evaluation standards.**
Medical VQA robustness to misleading text (reports, clinician hints, wrong priors); sycophancy in medical VLMs;
what A*-venue papers in 2024–2026 report as metrics and baselines for such claims (AUC vs accuracy, calibration,
significance, multiple models/scales). Key question: what a reviewer will require for a claim like "training-free,
signal-driven depth re-execution reduces text bias across models".

## Final synthesis (the orchestrator writes this after S1–S6)

`litreview_synthesis.md`:
1. The candidate **"where" signals** (per model, label-free) and the candidate **"when" signals** (per sample), each with
   its equation, its literature support, and its expected relation to our findings.
2. A theory sketch: why a second pass of an early layer on text tokens de-salients the text in late layers
   (as math where possible: residual update, attention softmax temperature/logit scale, norm growth).
3. The 3 most novel method designs we could build on those signals, with what to measure first to confirm or kill each.
4. The papers closest to us (risk of "already done") and the exact differences.
