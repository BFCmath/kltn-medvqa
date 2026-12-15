# Prior-art check (alphaxiv; all papers below were read, not just abstracts)

## A. Re-execute early layer (layer 1), text positions only, once -> fewer misleading-text flips
- 2612.11435 Latent Depth Recursion (Kim+): enumerates every route "re-execute block [s,e] once", incl. single layers (s=e), on frozen MLLMs incl. Qwen2.5-VL-7B (407 routes). Oracle/per-category routes; perception best routes are early (e.g. (2,2) for grounding/counting on InternVL3.5-2B). Goal is accuracy/post-training analysis, not text-conflict. Positions = all tokens as far as read.
- 2611.30480 Lobals: training-free, re-forwards a window in [attention-sink onset, penultimate layer] (Qwen3-VL, InternVL3.5), window chosen by visual-attention ratio, k=3/9; POPE gains tiny (+0.1..0.4); RANDOM window nearly equal. Operator differs: penultimate state is fed back into an earlier window for the current decode token. They report early region [1,6] is destructive (cos 0.28) and exclude it.
- 2605.23872 Training-Free Looped Transformers: damped/RK loop of ~4 mid layers (depth fraction 0.45-0.60); naive repetition degrades, wide windows collapse; small models fail. LLM text only.
- 2507.07996 CoLa / 2606.06574 PoLar: MCTS/learned per-sample skip+repeat programs; early layers kept most; one repeat usually enough (PoLar Finding 4). Oracle search, math/ARC.
Verdict: PARTIALLY DONE. Single-layer, once-only re-execution in a frozen VLM, incl. Qwen2.5-VL-7B, exists as an oracle (2612.11435). NOT found: restriction to text-token positions; target = misleading-text flip rate; fixed layer 1 as the repeat; random-norm-matched control showing partial effect (Lobals' random-window result is the nearest analogue and supports a "perturbation, not refinement" reading). Caveat: I did not see 2612.11435's per-layer table for layer 1 on Qwen2.5-VL, so check it before claiming layer 1 is unexplored.

## B. Logit lens: image answer leads mid-layers, last 3 layers flip to text; skip last 2
- 2612.00761 Knowing Without Saying: LLM context-vs-prior conflict; evidence answer rises in middle layers and collapses in final ~40%; suppressing prior-restoring late-layer updates restores it (but harms 17-42% of clean answers). Text-only.
- 2410.11779 DeCo: VLM (LLaVA, Qwen-VL, etc.); true object recognised in preceding layers, suppressed late; adds anchor-layer logits (layers 20-28 of 32) to final logits. Hallucination/POPE/CHAIR, not misleading text. It mixes logits; it does not skip layers.
- 2606.28273 Vision-Default Prior-Override: Qwen2.5-VL 3B/7B etc.; conflict resolved in second half (52-76% depth), sparse late heads; patching, not early exit. Visual wins by default (opposite regime to yours).
- 2611.12883 arbitration heads: training-free head steering for image-vs-text conflict (Qwen2.5-VL-7B), includes PhD-icc.
Verdict: DONE as phenomenon (late-layer reversal, LLM and VLM). Only the instance (Qwen2.5-VL-7B, medical/POPE with injected misleading text, skip-last-2 early exit) is new; incremental.

## C. Gate loop on early-exit vs final disagreement
- 2611.12883: adaptive steering gated by cosine between image-only and text-only logit distributions (conflict detector), steering strength scaled; preserves aligned inputs.
- 2611.09957 HALMES: learned MLP on attention features triggers contrastive decoding only on risky segments (trained, not training-free).
- 2610.12981 EAB: calibrated selective routing by question type; keeps original prediction unless calibration supports intervention.
- DeCo/DoLa: layer-contrast always on, no gate.
Verdict: PARTIALLY DONE. Conflict-gated intervention is established (2611.12883, HALMES, EAB). Using intermediate-layer-readout vs final-output disagreement as the trigger for a layer loop was not found. Novel in form, modest in principle.

## Noise/perturbation of text (relates to A's random control)
- 2604.12424 DeP: perturbs the prompt LEXICALLY (word replacement) as a probe and contrasts logits/attention; LLaVA-1.5/InstructBLIP; not embedding/hidden-state noise, not a fix by itself. No paper found doing random hidden-state noise on text positions to reduce text reliance (one search only; not exhaustive).

## D. Layer index does not transfer 7B -> 3B
- Lobals: reusable region and best k are model-dependent ([4,27] for 2B vs [8,35] for 8B).
- 2612.11435: best route differs per category/model; blind routes help less in larger models; single average route hurts some categories.
- 2605.23872: windows transfer by depth FRACTION (0.45-0.60), sub-3B models often negative.
Verdict: DONE qualitatively (index/model specificity expected). Your 3B sign flip is a data point; check whether it transfers by depth fraction (layer 1 is 1/28 vs 1/36) before presenting it as a finding.

## Bottom line
Novel core = text-position-only, single early-layer re-execution as a defence against misleading text, with perturbation-control framing and disagreement gate. Mechanism class (layer re-execution, frozen VLM) and B/D are prior art. Frame A as "when/why a cheap re-execution helps under conflict", not as discovering layer looping.
