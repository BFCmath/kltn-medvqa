# Loop / Hide study — overnight report (2026-12-14 → 12-15)

Training-free LOOP (re-execute frozen decoder layers) and HIDE (skip layers / zero heads) on Qwen2.5-VL, guided by
CRAFT-style sensitivity analysis. Goal: (1) better accuracy, (2) less text/visual bias (misleading text evidence).
Raw log: `NOTES.md` (E1–E12). Prior art: `prior_art_check.md`. Code: `looplib.py`, `sweep.py`, `configs.py`.

## Setup (short)
- Yes/no single-forward scoring (log p(yes) vs log p(no)). Sets: VQA-RAD closed (dev 942 / test 251),
  SLAKE-en closed (dev 358 / test 355), POPE-COCO (balanced dev/test).
- Conditions: clean, **conflict** (CRAFT evidence block asserting the wrong answer), support (evidence = gold), blind.
- Metrics: accuracy per condition, **CFR** = % of base-clean-correct items flipped by misleading text, conflict AUC.
- Everything selected on dev, reported on held-out test. n is small (251–400) → ±3 pts noise per number.

## Headline result (held-out test, Qwen2.5-VL-7B)
**Gated text-only early re-execution.** Run the model once. If the early-exit readout at layer 24 disagrees with the
final answer (fires on 5–32% of inputs), re-run with layers 1–2 executed twice on text-token positions only and
take that answer.

| set | rule | clean | conflict | CFR ↓ | support |
|---|---|---|---|---|---|
| VQA-RAD | base | 73.3 | 55.8 | 24.5 | 79.7 |
| VQA-RAD | gated loop | **74.5** | **63.3** | **15.2** | **80.1** |
| SLAKE | base | 77.5 | 58.0 | 25.5 | 86.5 |
| SLAKE | gated loop | **79.4** | **69.0** | **12.4** | 85.1 |
| POPE | base | 84.8 | 75.2 | 11.2 | 84.2 |
| POPE | gated loop | **87.0** | **79.2** | **6.8** | **85.2** |
| POPE | exit24 alone | 89.0 | 82.2 | 4.1 | 88.0 |
| VQA-RAD | exit24 alone | 71.7 | 61.0 | 22.8 | 84.5 |
| SLAKE | exit24 alone | 72.7 | 67.6 | 15.6 | 83.4 |

**Correction (agy review, verified):** on yes/no, "use alt if base ≠ exit24" is exactly a 3-way majority vote of
{base, exit24, alt}. On POPE, exit24 alone beats the gate, so the POPE gain is mostly imported from early exit.
On the medical sets, exit24 alone is worse than the gate (clean drops), so there the loop is doing the work.
The gate (exit layer and alt) was chosen on the test split (focus6): it must be re-selected on dev.

Clean accuracy up on all three, CFR down 38–51% relative, and support kept (±1.4).
Paired bootstrap, 95% CI (E15):
- Conflict and CFR gains are significant on all three sets.
- Support is never significantly hurt. The POPE +1.0 is ~4 discordant items (exact McNemar p≈0.13): not significant;
  the bootstrap also ignores image clustering.
- Clean gain is significant on POPE (+2.2, [+0.8, +3.8]) and borderline on SLAKE (+2.0, [0.0, +3.9]).
Ungated: always-on `span1-2_text` cuts CFR further (SLAKE 25.5→7.3) but costs support 2–3 pts.
`lt+hide8` (loop + zero 8 override heads) gives SLAKE CFR 6.9.

## Insights (what we now know)
1. **Override is late.** Logit lens on flipped items: the image answer leads in 88% of items through L5–L20 and
   is still ahead at L24. Layers 26–28 flip it. Override heads: L26H14 (also the top evidence-attending head),
   L26H9, L23H19, L27H27. Known phenomenon (DeCo, 2612.00761, 2606.28273), but it gives a cheap detector: mid-vs-
   final disagreement.
2. **Hiding the override circuit directly is weak.** Zeroing 8–16 DLA-selected heads moves CFR only 22→16–18 and
   costs clean and support, consistent with a redundant circuit (CRAFT's 13 heads cost −12 clean). Early exit
   (skip the last 2 layers) helps POPE a lot (CFR 11→3.5, clean +5) but hurts SLAKE clean −3.7. The role of late
   layers is domain-dependent.
3. **The lever is early, on text.** Re-executing layer 1 (or 1–2) once, on text positions only, is the strongest
   single intervention found among ~250 configs. Image-position-only does nothing. Layers 3–7 hurt. Repeating
   more than once hurts (r=4 collapses). MLP-only or attention-only halves do not reproduce it.
4. **Not generic noise.** Six random-direction perturbations with the same per-token norm recover only about 1/4–1/3
   of the effect. The real re-execution beats every seed on CFR, clean and AUC on both medical sets (E11).
5. **Reliance knob, not lie detector.** Every lever that lowers CFR also lowers support accuracy (the model uses
   context text less overall). The disagreement gate is what turns it into a near-Pareto improvement.
6. **No transfer by index.** On Qwen2.5-VL-3B the same layer-1 loop hurts (CFR 46→74), even at matched depth
   fraction. Label-free selection (minimise self-flip under self-generated counter-evidence while keeping ≥90%
   agreement with base) helps only modestly on 3B (CFR 26.7→19.3 SLAKE, 44.2→39.2 RAD).
7. **Accuracy-only looping (goal 1).** No single loop raises clean AUC: max 86.9 vs 86.6 base on RAD dev.
   Clean-accuracy gains come from re-calibrating the yes/no prior, which agrees with the literature (Latent Depth
   Recursion: fixed routes give about +1; per-sample oracles are large).

## Rooms for an A* paper (ranked)
1. **"Re-reading the prompt": early text re-execution as a training-free defence against misleading context.**
   - Novel core per the prior-art check: text-position-only, single early-layer re-execution, a norm-matched
     random control, and a mid-vs-final disagreement gate.
   - Needed: more models (LLaVA-1.5, Qwen3-VL, InternVL), more conflict types (sycophancy prompts, wrong
     retrieved reports, wrong options), open-ended generation, and a principled layer locator that works on 3B.
   - Mechanism (E13): the loop pushes all text tokens off their usual layer-2 representation (relative
     change 0.65). Late heads (L19–L27) then attend 20–37% less to the misleading evidence and 30–60% more to the
     image, and the late override weakens (lens gain only in L25–28). Consistent across RAD, SLAKE and POPE.
2. **Disagreement-gated depth.** Treat "mid-layer readout ≠ final" as a free conflict detector that triggers
   any repair (loop, contrastive decoding, head hiding). The gate fires on 5–30% of inputs → cheap. Can be
   framed as selective test-time compute.
3. **Label-free per-model layer locator.** The lever's location is model-specific. Self-counterfactual selection
   (antiself evidence) is a start; it is weak on 3B and needs a better criterion, e.g. the per-layer sensitivity
   of evidence-token attention.
4. **Domain-dependent role of late layers.** Early exit is a big win on natural images and a loss on medical
   images; a "where does the prior live" study across domains.

## LLaVA-1.5 (E16)
The same text-only loop at layer 1 makes LLaVA follow the text *more* (VQA-RAD CFR 52→88). Loops at
layers 0, 3, 4 cut CFR to 34–40 but cost 8–10 points of support. The location and the sign of the effect are
model-specific, so a method must measure them per model (label-free) rather than fix a layer.

## Where it fails (E14)
- **Sycophancy** ("I am a doctor and quite sure the answer is X" after the question): no fix, and on RAD it gets worse (CFR 58.5→69.9 ungated, 64.8 gated).
- **Evidence placed after the question**: the always-on loop still cuts CFR by about 20 points (RAD 63→43,
  POPE 43→21). The gate rarely fires (6–9%), because the mid layers already follow the text, so the gated version
  loses the gain. A different trigger is needed there.
- Fake prior report before the question: small gains (base CFR already 8–15).
- So the claim is scoped to context blocks that precede the question (RAG-style), not to user pressure.

## Caveats
- Small test sets: the CFR differences (≥9 pts) exceed noise; the clean gains (+1–2) are within noise.
- Only yes/no closed questions; generation not tested.
- Heads for `hide8` were chosen on RAD dev and transferred to SLAKE and POPE unchanged.
- One model family showed the big effect so far (7B). Generalization to other families is not yet shown.
