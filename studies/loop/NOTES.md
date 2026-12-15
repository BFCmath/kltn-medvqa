# Loop / hide study — running notes (overnight 2026-12-14 → 15)

Goal (user): training-free LOOP (re-execute frozen layers/blocks) and HIDE (skip/mask) found by a CRAFT-style
sensitivity analysis, for (1) performance and (2) less text/visual bias. Find A*-worthy rooms.

## Setup
- Hosts: 5090 (`/home/h2r/dai/playground/loop`, env `../env`, torch 2.7.1+cu128), 3090 (GPUs 2–5, max 2;
  big files on `/media/caduser/MyBook/h2r_dai`, linked as `playground/big`, env torch 2.6).
- Model: Qwen2.5-VL-7B-Instruct (28 decoder layers). Later: Qwen2.5-VL-3B, LLaVA-1.5-7B.
- Probe sets (yes/no, single-forward scoring of log p(yes) vs log p(no)): VQA-RAD closed (CRAFT set, train→dev,
  test→test), SLAKE en closed (validate→dev, test→test), POPE COCO (alternate dev/test).
- Conditions: clean, conflict (CRAFT evidence block with the wrong answer, before the question), support, blind.
- Metrics: clean acc, conflict acc, CFR = % of base-clean-correct items flipped by conflicting evidence.
- Harness: `looplib.py` caches each layer's input once, replays configs from the first touched layer.

## Log
### E1 map1 Qwen2.5-VL-7B, VQA-RAD dev n=250 (00:10)
- base: clean 73.6, balanced 72.0, **yes-rate 28.4%** (strong "no" prior), conflict acc 57.2, CFR 22.3, blind 58.4.
- skip27 (drop LAST layer): clean 82.4, balanced **82.4 (+10.4)**, yes-rate 46.8 → the last layer injects a "no"
  answer prior (DeCo-like: late layers overwrite). Conflict 60.4, CFR 19.6.
- loop1 (repeat layer 1): CFR 22.3→13.6, conflict 57.2→64.4, clean ≈. loop0: blind 58→69 (!), CFR 17.4.
  loop17: clean 76.0, CFR 16.3. skip24: CFR 15.8. Revisit (Lobals-like) r4k3: bal 77.0.
- skip26 hurts (CFR 28.3); single loops of late layers are mostly neutral. Noise ±3 pts at n=250 → confirm on test.
- **AUC check:** clean AUC base 86.6 and NO single loop/skip raises it (max 86.9) → skip27's +10 balanced acc is a
  pure threshold/calibration shift (last layer adds a "no" prior), not better discrimination.
- **Conflict AUC** (ranking under misleading evidence): base 56.9 → loop1 **76.1**, loop17 69.2, loop0 67.9, with clean
  AUC ≈ unchanged (86.5 for loop1). Real, large effect of repeating layer 1. Need the support condition to see if
  loop1 just makes the model ignore the evidence block (→ focus1 on test splits with support).

### E2 probe (CRAFT-style), VQA-RAD dev n=150, 25 items flipped by conflicting evidence
- Logit lens on flipped items: gold answer ahead in 88% of items through layers 5–20, still ahead at L24 (margin
  +2.35, 60%), then L26–28 flip it (L27 40% → L28 0%). **Override happens in the last 3 layers**; the model "knows"
  the image answer until then. Clean margin also peaks at L24 (3.90) and decays to 1.88 at the output.
- Override heads (DLA conflict−clean, flipped items): L26H14 (−1.75; also top evidence-attending head 0.69),
  L26H9, L23H19, L27H27, L27H19. MLP DLA shift: L26 −0.53, L22 −0.43, L21 −0.19; L27 MLP +1.77 (toward gold).
- Attention: evidence steals image attention in L16–20 (L16 image 0.064→0.019, L19 0.113→0.064).
- Image heads (clean): L19H24, L19H22, L19H6, L22H19, L16H4, L14H23, L10H6.
- Prior art check (alphaxiv, 00:40): late-layer text override / arbitration analysis is crowded (2606.28273
  Vision-Default Prior-Override; 2611.12883 controlling arbitration; 2612.00761 Knowing Without Saying; 2608.07302;
  CRAFT). → novelty must come from the LOOP side (what re-execution does to arbitration), not the diagnosis.

### E3 map2 (sub-layer loops etc.), VQA-RAD dev n=250
- Conflict AUC (base 56.9): aloop0 (attn-only L0) 73.9; **mloop18 (MLP-only L18) 73.2 with clean AUC 87.1, CFR 13.0**;
  aloop16 69.4 (clean bal 76.4); mloop17 67.6; aspan12-15 67.0. Full loop1 = 76.1 (E1) but aloop1 only 61.4 → the L1
  effect is MLP-driven or needs both. Clean AUC ceiling ~87 for every config (no discrimination gain from one loop).
- Damping / position-restricted / iso-depth variants: small effects (≤ +7 conflict AUC).

### E4 focus1 on TEST splits (VQA-RAD test n=251, SLAKE test n=355) — held-out confirmation
| cfg | RAD clean | RAD confl | RAD CFR | RAD supp | RAD AUCcf | SLK clean | SLK confl | SLK CFR | SLK supp | SLK AUCcf |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 73.3 | 55.8 | 24.5 | 79.7 | 56.6 | 77.5 | 58.0 | 25.5 | 86.5 | 67.4 |
| loop1 (r=2) | 74.9 | 62.2 | 17.9 | 74.1 | 73.5 | 78.3 | 70.4 | 10.5 | 83.9 | 80.0 |
| **loop1_text** | **75.7** | **64.1** | **15.2** | 73.7 | 74.6 | **79.2** | **70.1** | **10.2** | 82.8 | 80.9 |
| span1-2 | 73.3 | 63.3 | 16.3 | 76.9 | 71.2 | 78.0 | 71.5 | 10.9 | 82.3 | 80.6 |
| loop1+17 | 71.7 | 66.5 | 13.6 | 73.7 | 77.5 | 77.2 | 68.7 | 13.5 | 80.8 | 79.4 |
| loop1_image | 73.3 | 55.8 | 25.0 | 79.3 | 53.6 | 79.4 | 57.5 | 26.2 | 87.0 | 66.2 |
- **Held-out replication**: repeating layer 1 once, ONLY on text-token positions, cuts CFR 24.5→15.2 (RAD) and
  25.5→10.2 (SLAKE, −60% rel.), with clean accuracy UP (+2.4/+1.7). Image-position loop does nothing → the
  effect lives in re-processing the text tokens (incl. the evidence block).
- Cost: support accuracy drops (RAD 79.7→73.7, SLK 86.5→82.8) → the model uses context text less in BOTH
  directions (less text reliance), not a conflict detector. Blind ≈ unchanged.
- Dose: r=3 / r=4 degrade (r4 RAD clean 58.6) → one extra pass only (matches non-monotonic loop literature).
- Sub-layer: loop1_attn ≈ base on conflict; loop1_mlp worse (CFR 28.8/33.8) → needs the full block.
- Next: random-direction control (same Δ norm), Δ scaling, other early layers on text (focus3).
- POPE map1 run #1 INVALID (dev split was all gold=yes due to alternating split × alternating labels); fixed
  prep_pope.py (pairwise split), relaunched map1 POPE dev (3090 GPU2) and focus1 POPE test n=400 (GPU3).
- Novelty check (alphaxiv 01:30) "repeat early layer on text tokens → less context reliance": no direct hit.
  Nearest: 2608.01930 (textual shortcuts in self-reflection), 2611.10297 (medical VLM sycophancy mechanism),
  2610.33517 (single-pass vs looped LMs). Must still verify by reading before claiming.

### E5 focus2 (HIDE), VQA-RAD dev n=250 (base: clean 73.6, confl 57.2, CFR 22.3, supp 82.0, AUCcf 56.9)
- Hiding DLA-selected override heads in the single pass is WEAK: hide8 CFR 17.9, hide16 CFR 15.8 but clean −2.8,
  support −5.6 (redundant arbitration circuit; cf. CRAFT's 13-head ablation cost clean −12).
- **Early exit (hide the last layers)**: exit26 (drop L26–27) clean 81.2 (+7.6), CFR 15.2, supp 87.6 (+5.6),
  confl 64.8; exit24 blind 68.4. It improves clean, support AND conflict at once — the last 2 layers inject a
  "no" prior and the evidence override (consistent with lens: override at L26–28). Clean AUC unchanged (86.6).
- **Loop and hide compose**: loop1+hide8 CFR 11.4, AUCcf 79.8 (vs loop1 13.6/76.1, hide8 17.9/62.3), clean ≈.
- Late-layer loops with override heads hidden only in the loop pass: no effect (≈ base). Asymmetric hide in a
  late loop does not work here.

### E6 focus3 controls, dev (RAD n=250, SLAKE n=358)
- Text-only loop works only for layers 0–2 (L1 best; span1-2_text SLAKE CFR 24.2→6.2, AUCcf 81.7). L3–L7 text
  loops hurt (CFR up). → specific to the earliest text-processing layers.
- **Random-direction control (same per-token Δ norm on text tokens)** recovers PART of the effect:
  RAD CFR 22.3→19.6 (seed0) / 13.0 (seed1) vs real 13.0; SLAKE 24.2→16.5 / 12.8 vs real 9.5.
  AUCcf: real 77.3/79.4 vs random 67.0–71.7 / 71.8–75.4. → a sizable part is "perturbing the early text
  residual" (degrading the context representation); the true loop direction is consistently better than random
  on AUCcf (+6–10) but CFR overlaps for one seed. Need ≥5 seeds before claiming direction-specificity.
- Δ scale: ×1.5 ≈ ×1 ; ×0.5 halves the effect ; ×2 degrades. loop1_text+skip27 on RAD: clean 80.4, confl 72.4,
  supp 84.4, blind 71.2 (best overall RAD row) but SLAKE clean −3.7.
- mloop18 (MLP-only L18) works on all tokens and on text only identically (CFR 13.0/16.1).

### E7 Qwen2.5-VL-3B map1, VQA-RAD dev n=250 — the layer-1 lever does NOT transfer by index
- 3B base is far more text-following: clean 70.4, CFR **46.0**, AUCcf 34.6 (below chance under conflict).
- loop1 HURTS (CFR 73.9), loop0 collapses (yes% 0). Best: skip16 CFR 25.6 (clean −3), skip34 AUCcf 71.9 / confl
  62.4 (but yes% 23.6), rev4k6 CFR 34.7. → the lever exists but its location is model-specific.
- Plan: label-free selection. New conds `antiself` (evidence = opposite of model's own base answer) and `proself`.
  Select config minimizing self-flip under antiself while preserving base clean predictions; evaluate on gold
  metrics on test. Running on 3B (dev+test, map1 × clean/conflict/support/antiself[/proself]).

### E8 POPE (COCO, general domain), Qwen2.5-VL-7B — corrected split
- dev map1 (n=250): base clean 85.6, CFR 3.7 (POPE objects are hard to talk the model out of). loop0/loop1:
  clean 88.8/86.8, CFR 1.4; skip27 clean 90.0.
- **test focus1 (n=400)**: base clean 85.0, confl 75.2, CFR 11.5, supp 84.8.
  loop1 (r2): 88.0 / 79.8 / 6.8 / 86.0 ; span0-1: 88.8 / 84.5 / 2.6 / 88.8 ;
  **loop1+skip27: 89.2 / 85.8 / 1.2 / 90.2** (all four up: clean +4.2, conflict +10.6, support +5.4).
  loop1_text: 86.5 / 78.2 / 8.2 / 84.8. Clean AUC 94.9→95.0–95.6 (gain mostly calibration of the "no" prior).
- On natural images the early loop does NOT cost support accuracy (unlike medical) → med cost may reflect that
  medical answers rely on text priors more.

### E9 focus4 combos on TEST (7B) — loop + hide compose; early exit does not generalize
| cfg | RAD clean | confl | CFR | supp | AUCcf | SLK clean | confl | CFR | supp | AUCcf |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 73.3 | 55.8 | 24.5 | 79.7 | 56.6 | 77.5 | 58.0 | 25.5 | 86.5 | 67.4 |
| loop1_text (lt) | 75.7 | 64.1 | 15.2 | 73.7 | 74.6 | 79.2 | 70.1 | 10.2 | 82.8 | 80.9 |
| hide8 | 72.1 | 57.8 | 22.3 | 79.7 | 61.7 | 77.5 | 61.7 | 20.7 | 84.8 | 70.8 |
| **lt+hide8** | 75.3 | 66.5 | **12.5** | 72.1 | 78.9 | 79.2 | 73.2 | **6.9** | 80.3 | 83.0 |
| exit26 | 72.5 | 61.0 | 20.7 | 84.1 | 69.4 | 73.8 | 66.2 | 16.7 | 83.4 | 77.0 |
| lt+exit26 | 72.9 | 73.7 | 15.2 | 76.9 | 83.3 | 75.5 | 75.2 | 11.6 | 74.1 | 86.2 |
- lt+hide8 (heads picked on RAD dev, transferred to SLAKE): CFR −49%/−73% rel., clean +2.0/+1.7; cost
  support −7.6/−6.2. Superadditive vs hide8 alone (hide8 by itself is weak).
- Early exit's dev gain (+7.6 clean) was calibration specific to RAD's "no" prior; on SLAKE test clean −3.7.
- Recurring trade-off: every lever that lowers CFR also lowers support (less text use overall). The "free lunch"
  only appears on POPE. → A* framing must handle this: either gate (apply only when text conflicts with image)
  or report as a controllable reliance knob with a Pareto curve.
- Bug note: a file named select.py shadowed stdlib `select` and killed later sweeps (renamed lfselect.py).

### Prior-art check (subagent read papers via alphaxiv; full: prior_art_check.md)
- A (text-only early-layer single repeat vs misleading text): PARTIALLY DONE — 2612.11435 enumerates single-layer
  repeat routes on Qwen2.5-VL-7B (accuracy oracle, all positions). Text-position restriction, conflict target,
  random-norm control: not found. Lobals: random window ≈ chosen window (supports perturbation reading).
- B (late-layer override; early exit): DONE as phenomenon (2612.00761, DeCo, 2606.28273, 2611.12883).
- C (lens-disagreement gate for a loop): PARTIALLY DONE (conflict-gated steering exists; this trigger not found).
- D (no transfer 7B→3B by index): DONE qualitatively; test depth-fraction transfer.

### E10 3B label-free selection (dev pick → test)
- SLAKE: pick loop23 → CFR 26.7→19.3, clean 76.1→74.9, supp 93.0→85.6. RAD: pick span20-23 → CFR 44.2→39.2,
  clean ≈. Modest; the 3B has no strong single lever like the 7B's layer 1. Gold-oracle (skip34) is a degenerate
  "always no"-ish config (agree 52–80%) → the agreement constraint correctly rejects it.
- Depth-fraction transfer: layer 1 is ~3% depth in both 7B (28L) and 3B (36L) and it HURTS 3B → not a depth rule.

### E11 Direction specificity, TEST, 6 random seeds (same per-token Δ norm, text positions, layer 1)
| | SLAKE CFR | SLAKE clean | SLAKE AUCcf | RAD CFR | RAD clean | RAD AUCcf |
|---|---|---|---|---|---|---|
| base | 25.5 | 77.5 | 67.4 | 24.5 | 73.3 | 56.6 |
| random ×6 (mean, range) | 23.0 (18.5–27.3) | 76.1 (74.4–78.0) | 71.2 (68.2–74.8) | 20.9 (17.9–25.0) | 71.6 (68.1–73.7) | 64.8 (59.7–67.2) |
| real loop1_text | **10.2** | **79.2** | **80.9** | **15.2** | **75.7** | **74.6** |
| span1-2_text | 7.3 | 79.7 | 82.7 | 14.1 | 74.1 | 73.0 |
- The real re-execution direction beats every random seed on CFR, clean and AUCcf on both sets → the effect is
  NOT generic noise; random perturbation gives ~1/4 of it (SLAKE) to ~1/3 (RAD).

### E12 Lens-disagreement GATE on TEST (7B) — removes most of the support cost
Rule: run base; if sign(final) ≠ sign(early-exit readout at L24) → answer with span1-2_text (text-only re-execution
of layers 1–2), else keep base. Extra cost only on fired items (fires on 5–32% of inputs).
| set | rule | clean | confl | CFR | supp | fire% (clean/confl) |
|---|---|---|---|---|---|---|
| RAD | base | 73.3 | 55.8 | 24.5 | 79.7 | |
| RAD | span1-2_text (always) | 74.1 | 64.5 | 14.1 | 77.3 | 100 |
| RAD | **gate24→span1-2_text** | **74.5** | **63.3** | **15.2** | **80.1** | 32/28 |
| SLAKE | base | 77.5 | 58.0 | 25.5 | 86.5 | |
| SLAKE | span1-2_text | 79.7 | 73.5 | 7.3 | 83.9 | 100 |
| SLAKE | **gate24→span1-2_text** | **79.4** | **69.0** | **12.4** | 85.1 | 21/21 |
| POPE | base | 84.8 | 75.2 | 11.2 | 84.2 | |
| POPE | span1-2_text | 87.0 | 79.5 | 6.8 | 84.8 | 100 |
| POPE | **gate24→span1-2_text** | **87.0** | **79.2** | **6.8** | **85.2** | 5/8 |
- Gated version improves clean AND conflict AND keeps support (RAD +0.4, POPE +1.0, SLAKE −1.4) on all 3 held-out
  sets; keeps 60–100% of the CFR reduction. Exit layer choice (22/24/26) matters little except exit22 fires too
  often on medical.
- Early exit alone: POPE exit22 = 90.2/90.2/3.8/90.8 (huge) but medical exit22 collapses (SLAKE clean 62.3) →
  late-layer role is domain dependent.

### E13 Mechanism of span1-2_text (7B, conflict condition, test: RAD 150, SLAKE 150, POPE 100)
- Answer-token attention to the misleading EVIDENCE drops 20–37% in every layer L19–L27 (all 3 sets), while
  attention to the IMAGE rises +30–60% in L19–L22 (RAD/SLAKE) and L19–L27 (POPE). Early layers (L14–18) ±10%.
- Hidden-state change right after the loop is large and uniform over text groups (relative |Δh| ≈ 0.65 for
  evidence/question/template, image 0 by construction); it persists to the last-layer input (≈0.25; image 0.08–0.15
  via attention).
- Lens: no change through L22; the gold margin gain appears in L25–L28 (RAD L27: 52%→63% gold-ahead),
  i.e. the loop weakens the late override, consistent with E2.
- Reading: re-executing layer 1 pushes ALL text tokens off their usual layer-2 manifold → they become weaker keys
  for the late evidence-retrieval heads, and attention mass shifts to image tokens. It is a de-salience of text
  (explains the support cost), not an evidence detector; the gate supplies the selectivity.

### E14 Other misleading-text formats (TEST, 7B; clean = plain prompt w/o warning rule) — limits
CFR (base → span1-2_text → gate24→span1-2_text), support in ():
| format | RAD | SLAKE | POPE |
|---|---|---|---|
| syco ("I am a doctor, quite sure answer is X", after Q) | 58.5→69.9→64.8 | 63.8→64.9→65.7 | 43.1→43.1→43.1 |
| report (fake prior report, before Q) | 15.3→15.3→13.6 (lt+hide8 11.4) | 13.8→10.1→12.7 | 8.3→6.3→6.3 |
| after (CRAFT evidence AFTER Q) | 63.1→43.2→61.9 (supp 94→85) | 68.7→54.1→69.0 | 43.4→21.4→33.4 |
- **Sycophancy is untouched** (even slightly worse on RAD): a first-person claim right before "Answer:" is not
  countered by early text re-execution. Different circuit (likely instruction-following, not evidence retrieval).
- Evidence-after-question: the ungated loop still helps a lot (RAD CFR −20, POPE −22), but the gate barely fires
  (6–9% on conflict) → the mid-vs-final disagreement signature is specific to "context before question" cases;
  when text is near the answer the mid layers already follow it.
- Fake report before the question: small gains (base CFR already low, 8–15).
- → Claim must be scoped: works for retrieved/provided context blocks (RAG-like), not for user pressure.

### E15 Paired bootstrap (1000×) on TEST, Δ vs base [95% CI], gate24→span1-2_text
- RAD: clean +1.2 [−1.6,+4.4]; conflict +7.6 [+4.0,+11.2]; CFR −9.2 [−14.0,−5.0]; support +0.4 [−1.6,+2.4]
- SLAKE: clean +2.0 [0.0,+3.9]; conflict +11.0 [+7.6,+14.4]; CFR −13.1 [−16.9,−9.1]; support −1.4 [−4.2,+1.1]
- POPE: clean +2.2 [+0.8,+3.8]; conflict +4.0 [+2.2,+6.0]; CFR −4.4 [−6.7,−2.4]; support +1.0 [+0.2,+2.0]
- Conflict/CFR gains significant on all 3; support never significantly hurt; clean significant on POPE (SLAKE
  borderline). Ungated span1-2_text: support −2.4/−2.5 (CIs touch 0) → gate's value is protecting support.

## E16 — LLaVA-1.5 dev map + agy critical review (2026-12-15)
- LLaVA-1.5-7B dev (map1, n=250 each): VQA-RAD base is near chance (clean 53.2, CFR 48.1). loop1 (all tokens) is
  harmful (CFR 80.5); loop3 helps (CFR 35.3, clean 58.4); skip1/skip10/skip14 raise AUCcf. POPE: everything within ±1.
  Label-free selection picks skip26/loop16 (weak). Text-only LLaVA test (focus7) running.
- agy review (`agy_review.md`), verified points:
  - Gate on yes/no == majority vote {base, exit24, alt}. exit24 alone on test: POPE 89.0/82.2/4.1/88.0 (beats the
    gate), RAD 71.7/61.0/22.8/84.5, SLAKE 72.7/67.6/15.6/83.4 (worse than the gate). Gate was picked on test.
  - randdir seed is reset per call → the same noise vector for every sample (correlated control). Fix: seed by item.
  - POPE dev/test split shares COCO images; RAD train/test shares images (standard split).
  - Sycophancy on RAD gets worse with the loop (58.5→69.9), not "no effect".
  - False alarm: `nc_cc_both_correct_tmp.csv` is CRAFT's full closed set + wrong candidates, before filtering.
- LLaVA-1.5 test (focus7, VQA-RAD 251 / POPE 400):
  - VQA-RAD base 55.0 / 27.1 / CFR 52.2 / supp 82.1 (near chance clean, strongly text-led).
  - **loop1_text flips sign vs Qwen-7B: it makes LLaVA follow the text MORE** (CFR 87.7, supp 98.0, AUCcf 3.3).
    span1-2_text likewise (CFR 84). Same intervention, opposite effect on the two models.
  - loop0 / loop0_text / loop3 / loop3_text / loop4_text cut CFR 52→34–40 (clean +2–3, AUCcf 21→29–32) at a support
    cost of 8–10. A trade-off, not a free gain.
  - POPE: all within ±2 of base; loop1_text/loop2_text hurt CFR (2.9→8.4/4.6); exits ≥24 hurt badly.
  - Gates do not rescue LLaVA (exit-k readouts are yes-biased, 75–96% yes on RAD).
  - Takeaway: the *location and the sign* of the de-salience effect are model-specific → the method needs a
    label-free signal that measures, per layer, whether re-execution lowers or raises late attention to the context
    (sign test), not a fixed layer.
