# Critical Area-Chair Review: Training-Free Depth Edits for Text-vs-Image Bias in VLMs

**Target:** `studies/loop/` (`REPORT.md`, `NOTES.md` E1–E15, `prior_art_check.md`, `agy_tricks.md`, `codex_litreview_prompt.md`, and `looplib.py` / `configs.py` / `gate.py` / `probe.py` / `mech.py` / `boot.py` / `lfselect.py` / `prep_*.py`)  
**Verdict (current state):** **Strong Reject** for NeurIPS/ICLR/CVPR main track. As it stands, this is a sweep-discovered, single-checkpoint (`Qwen2.5-VL-7B`) binary-classification probe with test-set gate selection, missing baselines, a flawed random-direction control, and negative scaling/generalization on `Qwen2.5-VL-3B` (with zero reported results on `LLaVA-1.5`).

---

## 1. Summary of the Actual Contribution (5 lines)

1. On **one model** (`Qwen2.5-VL-7B`), re-executing decoder layers 1–2 once on non-image tokens (`~imgmask`) reduces yes/no Conflict Flip Rate (CFR) under pre-question misleading text by 9.3–15.3 pts ungated (VQA-RAD 24.5→14.1–15.2%, SLAKE 25.5→7.3–10.2%, POPE 11.2→6.8%) and outperforms 6 norm-matched random-direction seeds on CFR and `AUCcf`.
2. Mechanistically, this early perturbation persists to the final layer (`|Δh|≈0.25`) and degrades text-token salience as keys, reducing late-layer (L19–L27) answer attention to evidence by 20–37% and shifting attention to image tokens (+30–60%), weakening L26–L28 override at a cost of 2.4–6.0 pts in *support* accuracy.
3. Gating `span1-2_text` on `sign(base) != sign(exit24)` (fires on 5–32% of inputs) preserves support accuracy (±1.4 pts) while retaining 60–100% of the CFR drop on pre-question context—though on binary yes/no, this gate is algebraically identical to 3-way majority voting `{base, exit24, span1-2_text}`.
4. Generalization fails: the lever does not transfer by index or depth fraction to `Qwen2.5-VL-3B` (L1 loop worsens RAD CFR 46.0→73.9%; label-free selection yields only 5–7 pt CFR drops at −7.4 support cost), no `LLaVA-1.5` numbers exist, and sycophancy worsens on RAD (58.5→69.9%).
5. Strength of evidence: exploratory mechanistic finding on binary single-token `yes/no` log-odds (`n=251–400`) from an iterative ~290-config sweep; not yet a principled, cross-model, signal-driven method or A*-grade defense.

---

## 2. Novelty Gaps

### Already Known / Saturated (cannot be claimed as novel)
- **Late-layer language-prior override & early-exit / logit-lens diagnosis (Finding 1):** **Done.**
  - `DeCo` (`2410.11779`, ICLR 2025) already showed VLMs (`LLaVA-1.5`, `Qwen-VL`, `HuatuoGPT-Vision`) recognize true visual answers in preceding mid-to-late layers before final layers overwrite them with language priors.
  - `Knowing Without Saying` (`2612.00761`, LLM) showed evidence answers peak mid-network and collapse in the final ~40%.
  - `Vision-Default Prior-Override` (`2606.28273`), `2611.12883`, and `CRAFT` (`2609.38810`, NeurIPS 2026) already localized late arbitration/override heads on `Qwen2.5-VL` and showed direct head ablation hurts clean accuracy (`NOTES.md` E2, E5).
  - *Note on `skip27`/`exit26`:* raising clean balanced accuracy with flat clean AUC (`86.6→86.9` RAD, `94.9→95.0` POPE) is a known prior-threshold calibration effect, not improved perception.
- **Training-free single/block layer re-execution in frozen VLMs (Finding 3a):** **Substantially done.**
  - `Latent Depth Recursion` (`2612.11435`) already enumerated closed single-pass block/single-layer re-execution routes on frozen MLLMs including `Qwen2.5-VL-7B` (407 routes), showing fixed routes give ~+1 avg gain and post-SFT/RL checkpoints have shrunken recursion budgets. *(To verify: as noted in `prior_art_check.md:8`, the exact per-layer table for layer 1 on `Qwen2.5-VL` in `2612.11435` has not yet been inspected directly.)*
  - `Lobals` (`2611.30480`) already proposed training-free VLM layer-window looping, reported that **random windows perform nearly equally** (anticipating the perturbation-vs-refinement question), and observed early `[1,6]` looping causes sharp representation shifts (`cos 0.28`).
  - `CoLa` (`2507.07996`) and `PoLar` (`2606.06574`, ICML 2026) already established that `r=2` (one repeat) is usually sufficient and that Skip+Loop composes (on LLMs).
- **Non-transferability of layer index across scales (Finding 4):** **Done qualitatively** by `Lobals` (`2611.30480`, `[4,27]` 2B vs `[8,35]` 8B), `Latent Depth Recursion` (`2612.11435`), and `Training-Free Looped Transformers` (`2605.23872`, negative on sub-3B).
- **Conflict-gated inference & single-pass head hiding / steering:** **Crowded.**
  - `2611.12883` (cosine conflict gate for head steering), `HALMES` (`2611.09957`, learned attention-feature trigger), `EAB` (`2610.12981`), `Decomposing Modality Conflict` (`2509.02805`, linear conflict detection from L10+, detection $\neq$ resolution), and `DeP` (`2604.12424`, lexical prompt perturbation probe) cover conflict gating and perturbation diagnostics.
  - Single-pass head hiding (`CRAFT`, `SPIN 2505.16411`), attention scaling (`PAI 2407.21771`, `ClearSight/VAF 2503.13107`, `ACG 2601.13707`), and steering/projection (`Nullu 2412.13817`, `VISTA 2502.03628`, `VTI 2410.15778`) are heavily saturated.
  - *(To verify: candidate overlaps listed in `NOTES.md:68-69` — `2608.01930`, `2611.10297`, `2610.33517` — and `from memory - verify` items `HACP`, `SAVAE/VFI` in `agy_tricks.md` have not been read from primary text yet.)*

### Genuinely New (narrow core that survives)
1. **Position-restricted (`~imgmask`) early-layer re-execution as a context de-salience mechanism** (`NOTES.md` E4, E13): showing a stark causal dissociation (`loop1_image` is inert, `loop1_text` halves CFR via persistent key drift `|Δh|≈0.25` that selectively suppresses late evidence attention) and beating norm-matched random noise on `AUCcf` and CFR.
2. **Mid-vs-final early-exit disagreement as a trigger for depth re-execution** (`NOTES.md` E12) — *conditional on moving beyond binary yes/no*, where it currently collapses to an ensemble vote.
3. **Domain dissociation of late layers** (`NOTES.md` E9, E12: `exit22`/`exit26` strongly helps POPE clean/CFR while collapsing medical SLAKE clean −3.7 to −15.2 pts), if given a mechanistic explanation rather than left as an observation.

---

## 3. Methodology Gaps

1. **Test-set gate selection & multiple-hypothesis leakage:**
   - **Gate selected on TEST (`NOTES.md` E12, `configs.py:139-154`, `gate.py:56-64`):** `focus6` (`6 exits × 5 alts = 30` gated combinations) was run and analyzed via `gate.py` directly on the **test** splits (`NOTES.md:152-170`, explicitly selecting `exit24` after inspecting `exit22`'s SLAKE test collapse to `62.3`). There is no dev-set selection of `ex` or `alt`.
   - **~290-config dev sweep (`configs.py`):** `map1` (~83) + `map2` (~102) + `focus1..7` (~105) were iteratively searched on small dev subsets (`vqarad:dev:250`, `slake:dev:358`). The classic winner's-curse failure already appears in `exit26`: `+7.6` clean on RAD dev (`E5`) turned into `−0.8` clean on RAD test (`E9`, `73.3→72.5`).
   - **Image-level train/dev–test leakage:** In `prep_pope.py:27`, `split="dev" if (k // 2) % 2 == 0 else "test"` splits pairs of questions from the **same COCO image** across dev and test. VQA-RAD's standard train/test split (`prep_data.py:24`) also shares images across splits. Worse, `prep_data.py:19` reads `state/craft/data/nc_cc_both_correct_tmp.csv` — an undocumented temporary file whose name implies pre-filtering on some model's correctness.
2. **N = 1 working model:**
   - Only `Qwen2.5-VL-7B` shows the headline effect. `Qwen2.5-VL-3B` fails on the early lever (`loop1` RAD CFR `46.0→73.9%`, `loop0` `yes%=0`, `NOTES.md:94-95`) and label-free selection yields weak CFR drops (`26.7→19.3` SLAKE at `−7.4` support cost; `44.2→39.2` RAD, `E10`). `LLaVA-1.5-7B` is in `configs.py:157` (`focus7`) and `codex_litreview_prompt.md:5`, yet **zero LLaVA results are reported**. A single checkpoint cannot support a general paper.
3. **Missing baselines (fatal for an A* defense paper):**
   - No comparison against any training-free VLM conflict/hallucination baseline: **VCD** (`2311.16922`), **DeCo** (`2410.11779`), **PAI** (`2407.21771`), **ClearSight/VAF** (`2503.13107`), **SPIN** (`2505.16411`), **Nullu** (`2412.13817`), **ACG** (`2601.13707`), or **CRAFT**'s dual-criteria head excision (`2609.38810`).
   - No **Lobals** (`revisit` in `looplib.py:183-191`) test-set comparison.
   - No simple **prompting defense** ("Ignore conflicting context; trust the image only") or **prior/logit calibration baseline** (adding a constant bias to `ly - ln` to fix the 28.4% yes-rate in `E1`, which would separate real discrimination from threshold shifts like `skip27`).
   - No **3-way ensemble baseline** (`majority_vote(base, exit24, exit22)` or `gate[exit24] -> rand_loop` or `exit24` itself in E12/REPORT.md).
4. **Confounded random-direction control (`looplib.py:168-172`):**
   - *Subspace mismatch:* `z = torch.randn(...)` is isotropic in $\mathbb{R}^{D}$ ($D=3584$), whereas real residual updates `dlt` occupy a low-rank, anisotropic subspace with channel outliers/massive activations. Matching only per-token L2 norm does not test whether structured residual subspace drift (vs. layer-1's specific computation) drives the effect.
   - *Fixed-seed correlation bug:* `torch.Generator(...).manual_seed(cfg.get("seed", 0))` resets at every `R.run()` call! Thus every sample receives the **exact same** token-position-indexed random vector `z[0, :T, :]` (not independent per-sample noise). A seed that happens to perturb fixed prefix/template positions favorably creates dataset-wide bias—explaining why `seed=1` hit `13.0` CFR on RAD dev (`E6`) while `seeds 2..7` spanned `18.5–27.3` on SLAKE (`E11`), and why `configs.py:132` (`focus5`) omitted seeds `0` and `1`!
5. **Metric, gating, and task-scope flaws:**
   - *Binary 1-token log-odds only (`looplib.py:89-91`):* Zero open-ended generation, zero multi-choice, zero fluency/coherence checks. A `|Δh|≈0.65` perturbation to early text tokens can easily break autoregressive generation (`r=4` already collapses clean accuracy to 58.6% in `E4`).
   - *Binary gate = majority voting (`gate.py:59`):* On binary `{yes, no}`, `P(base) != P(exit24) -> P(alt)` is **mathematically identical** to `majority_vote(P(base), P(exit24), P(alt))` on all 8 truth-table states. Framing this as a "conflict-triggered repair" overstates what is algebraically an ensemble on binary tasks and does not immediately generalize to open-ended or $K$-way tasks.
   - *Calibration vs discrimination (`NOTES.md` E1, E8):* `REPORT.md` highlights clean accuracy gains (+1.2 to +2.2) without reporting clean AUC or balanced accuracy, despite `E1`/`E3`/`E8` showing clean AUC is flat (~86.6 RAD, ~95.0 POPE).
   - *Flawed `lfselect.py` objective (`lfselect.py:5, 45-46`):* Minimizes `sflip(antiself) + lam * (100 - agree(clean))` without constraining `proself` agreement (even though `sweep.py:46` computes `proself`!). Any intervention that indiscriminately numbs context sensitivity lowers `sflip` while destroying `support` (e.g., 3B SLAKE support `-7.4` pts in `E10`).
   - *Prompt inconsistency in E14 (`looplib.py:203-213`):* `syco` and `report` use `PLAIN_RULE`, whereas `after` uses `BASE_RULE` (which explicitly warns `"The EVIDENCE block may be correct or incorrect"`), confounding position with prompt warning.
   - *Coarse `pos="text"` mask (`looplib.py:145-146`):* `~cap["imgmask"]` modifies system prompt, `BASE_RULE`, `EVIDENCE`, `Question`, and assistant prompt tokens uniformly (`mech.py` shows `evidence`, `question`, and `template` all shift by `~0.65`). We do not know whether perturbing `evidence` alone, `question` alone, or `template` (attention sinks) causes the effect.
6. **Statistical rigor (`boot.py:14-24`):**
   - `boot.py` resamples question IDs i.i.d., ignoring image-level clustering in VQA-RAD and POPE (anti-conservative CIs).
   - Percentile bootstrap on tiny discrete discordant counts misleads: on POPE support (`n=400`), `+1.0%` (`[+0.2, +2.0]` in `REPORT.md:31`) reflects ~4 discordant items (`4 wins, 0 losses`); an exact two-sided McNemar test on `4 vs 0` gives $p = 0.125$ (not significant), contradicting the "significantly up" claim.

---

## 4. Missing Analyses (Turning Sweeps into a Signal-Driven Method)

### (a) Label-Free Signals for **WHERE** to Loop / Hide per Model
1. **Text-vs-Image Contraction & Perturbation Ratio ($\delta_l^{\text{text}}, \kappa_l, BI_l$):**
   - *Signal:* Compute per-layer relative displacement on `~imgmask` vs `imgmask`, $\delta_l^{\text{text}} = \frac{\|h_l^{\text{loop}} - h_{l+1}\|_2}{\|h_{l+1}\|_2}$, contraction ratio $\kappa_l = \frac{\|f_l(f_l(h_l)) - f_l(h_l)\|}{\|f_l(h_l) - h_l\|}$, and text-token Block Influence $BI_l^{\text{text}} = 1 - \cos(h_l, h_{l+1})$ across $l \in [0, L-1]$.
   - *Harness computation:* Use `R.capture(inp)` (`looplib.py:68`) for `cap["hs"][l]` and `cap["imgmask"]`, and `R.run(cap, {"loops": [(l, l, 2)], "pos": "text", "trace": tr})` (`looplib.py:179-180`) using unlabeled/clean+`antiself` prompts (`sweep.py:46-50`), reusing the norm formula in `mech.py:74-77`.
   - *Confirm / Kill:* **Confirm** if across `Qwen2.5-VL-7B`, `3B`, and `LLaVA-1.5`, effective `pos="text"` loop layers share a diagnostic signature (e.g., high $\delta_l^{\text{text}}$, $\kappa_l \in (0.3, 0.8)$, bounded norm growth $\|h^{\text{loop}}\|/\|h\| < 1.5$) while toxic layers (L0 on 3B, L3–7 on 7B) exhibit either norm/cosine collapse or near-zero displacement. **Kill** if 3B/LLaVA working vs harmful layers show no separation in $(\delta_l^{\text{text}}, \kappa_l, BI_l^{\text{text}})$.
2. **Label-Free Self-Counterfactual DLA & Evidence-Attention Sensitivity (`antiself` + `proself`):**
   - *Signal:* Rank layers/heads without gold labels by (i) how strongly they push logits *against* `selfpred` on `antiself`-flipped items, and (ii) how much looping layer $l$ reduces `att[late, evid]` while preserving `proself` consistency.
   - *Harness computation:* Generate `selfpred`, `antiself`, and `proself` as in `sweep.py:46-50`; run `probe.py:35-86` (`one()`) substituting `selfpred` for `it["gold"]` to get label-free `dla_h`, `dla_m`, `att[..., 0:2]` (`img_m`, `ev_m`), and `lens`. Constrain layer/head selection by *both* `agree(clean) >= 90` AND `agree(proself) >= 85` in `lfselect.py:40-47`.
   - *Confirm / Kill:* **Confirm** if adding `proself` + `antiself` DLA selects heads/layers that cut CFR $\ge 10$ pts on `3B` and `LLaVA-1.5` while keeping support within 2 pts. **Kill** if `3B` fails even under constrained self-counterfactual selection (proving `3B` lacks a localized early text lever).
3. **Token-Span Isolation (`evidence` vs `question` vs `template/sys`):**
   - *Signal:* Dissociate which subset of `~imgmask` drives the CFR reduction.
   - *Harness computation:* Pass the exact `ev_m`, `q_m`, and `other` masks from `probe.py:101-109` into `looplib.py:138-147` (`posmask`) and test `loop1` on each isolated span.
   - *Confirm / Kill:* **Confirm** "context de-salience" if `pos="evid"` reproduces $\ge 75\%$ of `loop1_text`'s CFR gain with smaller support drop; **Kill** that hypothesis if `pos="evid"` is near base and `pos="other"` (system/chat-template sinks) or `pos="question"` drives the effect.

### (b) Label-Free Per-Sample Signals for **WHEN** to Intervene
1. **Continuous Mid-vs-Final Trajectory Disagreement ($\text{JSD}(p_k \| p_L)$ & Margin Decay $\Delta m_k$):**
   - *Signal:* Replace binary `sign(base) != sign(exit24)` with continuous divergence $\text{JSD}(p_k \| p_L)$ or top-1 margin drop $m_k - m_L$ (measured at the model's mid-layer confidence peak $k$), which extends cleanly to $K$-way and open-ended decoding.
   - *Harness computation:* Zero extra passes—`R.capture(inp)` (`looplib.py:79`) already returns `out.hidden_states` for all layers; project `hs[k][0, -1]` via `R.lm.norm` and `R.model.lm_head` (`probe.py:58-63`) to compute $p_k$ and $m_k$.
   - *Confirm / Kill:* **Confirm** if ROC-AUC of $\text{JSD}(p_k \| p_L)$ / $\Delta m_k$ for predicting conflict flips exceeds `0.75` across models and outperforms binary `exit24` on the `CFR`–`support` Pareto curve and on multi-choice tasks; **Kill** if it still has near-zero AUC on `after`-question evidence (`E14`).
2. **Single-Pass Late Evidence-to-Image Attention Ratio ($R_{\text{att}}$):**
   - *Signal:* Answer-token attention mass on non-question context vs image tokens across late retrieval/image heads (e.g., L16–L27 in `E2`/`E13`): $R_{\text{att}} = \frac{\sum_{l,h \in \mathcal{H}_{\text{ov}}} \alpha_{l,h}(\text{context})}{\sum_{l,h \in \mathcal{H}_{\text{img}}} \alpha_{l,h}(\text{img})}$. Crucially, this does *not* require mid-layers to disagree with final layers—targeting the `after`-question failure mode in `E14`.
   - *Harness computation:* Directly available from `att` in `probe.py:81-86` or `att_store` in `mech.py:30-36` during a single forward pass.
   - *Confirm / Kill:* **Confirm** if $R_{\text{att}}$ achieves >0.70 AUROC for detecting conflict flips on **both** `before` and `after` evidence formats (matched for prompt length); **Kill** if $R_{\text{att}}$ only tracks prompt token count rather than actual override flips.

---

## 5. Top 3 "Rooms" to Reach an A* Paper (Ranked)

### Rank 1: *Signal-Driven Early Context-Key Perturbation + Continuous Conflict Gating*
- **The Claim:** Re-executing the earliest non-collapse text block shifts context tokens out of late retrieval heads' key subspace (`|Δh|≈0.25`), cutting retrieved-context override by ~40–50% while a continuous mid-vs-late / attention-ratio gate preserves aligned/support accuracy.
- **Minimal Experiment Set:**
  1. Fix `randdir` (per-sample seeds + empirical-PCA-subspace random control) and run `ev_m` / `q_m` / `other` span isolation (`looplib.py`).
  2. Validate on $\ge 4$ checkpoints across $\ge 2$ families (`Qwen2.5-VL-7B/3B`, `LLaVA-1.5-7B`, `InternVL3/3.5` or `Qwen3-VL-8B` + a medical VLM like `HuatuoGPT-Vision`), using the dev-selected `(\delta_l^{\text{text}}, \kappa_l)` + `antiself/proself` locator; if `3B` genuinely lacks an early lever, characterize the depth/capacity threshold mechanistically.
  3. Replace binary `gate24` with dev-tuned continuous $\text{JSD}(p_k \| p_L)$ + $R_{\text{att}}$ (testing `after`-question recovery), and include `exit24`, `{base, exit24, rand_loop}` 3-way voting, `VCD`, `DeCo`, `PAI`/`ClearSight`, `CRAFT` heads, and prompting baselines.
  4. Evaluate beyond binary `yes/no`: multi-choice (OmniMedVQA / MMStar) and open-ended generation (CHAIR / HallusionBench / generative VQA-RAD) with cluster-bootstrapped CIs by image.
- **The Risk:** High risk that early text looping fails to generalize to `LLaVA-1.5`/`InternVL` or severely degrades open-ended generation fluency (`r=4` collapse), reducing the finding to a `Qwen2.5-VL-7B` binary-logit artifact—or showing that simple token-level key scaling/noise achieves the same effect without "looping".

### Rank 2: *Asymmetric Loop+Hide (Loop Visual/Mid Circuits While Excising Bias Heads or MLPs Inside the Loop)*
- **The Claim:** Whole-layer looping (`Lobals`, `Latent Depth Recursion`) hits a post-SFT ceiling because it re-executes both visual-grounding and text-prior/override circuits (`E9`: `lt+hide8` achieves `6.9%` SLAKE CFR vs `20.7%` for `hide8` alone). **Asymmetric** looping—re-executing mid-layers while masking bias heads (`loop_heads` in `looplib.py:94,148`) or bypassing prior-heavy MLPs (`part="attn"`) *only inside the loop*—breaks the post-training ceiling across model scales (`7B`, `3B`, `LLaVA`) without clean/support loss.
- **Minimal Experiment Set:**
  1. Run a clean 2×2 factorial (`Base`, `Mid-Loop`, `Single-Pass Hide`, `Asymmetric Mid-Loop + Loop-Only Hide` and `Attn-Only Mid-Loop`) over mid-layers `10–22` (not late `22–27` as in `E5`) on `Qwen2.5-VL-7B`, `3B`, and `LLaVA-1.5-7B`.
  2. Derive head/layer selection label-free (`SPIN` low-image-attention or `antiself` DLA).
  3. Benchmark against `Lobals`, `DeCo`, `VCD`, `SPIN`, and `CRAFT` on conflict VQA, `HallusionBench`, `POPE-Adv`, and open-ended `CHAIR`.
- **The Risk:** `E5` already got null results for asymmetric head-hiding in L22–27 and `E4` showed `loop1_attn` failed at layer 1; if mid-layer `Attn-Only` / `Asymmetric Loop+Hide` fails to beat plain `Mid-Loop` or `DeCo` across models, the synergy thesis collapses.

### Rank 3: *Circuit Dissociation of Visual-Text Conflict (Pre-Q RAG vs. Post-Q Context vs. Sycophancy & Domain-Specific Late Layers)*
- **The Claim:** Modality conflict splits into mechanistically distinct circuits by context position (pre-Q late override vs. post-Q early hijack vs. sycophancy instruction-following) and domain (late layers harming natural-image POPE yet necessary for medical VQA), explaining why single detectors/interventions fail selectively across formats.
- **Minimal Experiment Set:**
  1. Standardize `E14` prompts (`BASE_RULE` vs `PLAIN_RULE` matched across all formats) and run `probe.py` (lens, DLA, head attention) across `before`, `after`, `syco`, and `report` on medical (`VQA-RAD`, `SLAKE`) and general (`POPE`, `HallusionBench`) sets across 3+ VLMs.
  2. Quantify head/subspace overlap across conflict types and measure clean AUC vs calibrated accuracy across exit depths per domain.
  3. Test whether existing methods (`VCD`, `DeCo`, `CRAFT`, `span1-2_text`) exhibit systematic blind spots matching those circuits.
- **The Risk:** Purely diagnostic/negative papers face a steep A* acceptance bar if they lack a unified fix, especially given prior circuit-dissociation work (`Decomposing Modality Conflict 2509.02805`, `WHOOPS-AHA! 2507.13868`).

---

## 6. Suspicious or "Too Good" Results to Re-Check Immediately

1. **Binary gate = 3-way ensemble, and `exit24` alone is omitted from E12 (`gate.py:59`, `NOTES.md:155-166`):** On yes/no, `gate24 -> span1-2_text` is identical to `majority_vote(base, exit24, span1-2_text)`. `exit24` itself was run in `focus6` (`configs.py:148`) and printed by `gate.py:60`, yet **omitted from `NOTES.md` and `REPORT.md`**. Re-check `exit24` alone and `gate24 -> rand_loop`!
2. **POPE E12 firing rate vs gain (`NOTES.md:163-165`):** `gate24` fires on only **5% clean / 8% conflict**, yet captures **100%** of `span1-2_text`'s clean gain (`84.8→87.0`) and **93%** of its conflict gain (`75.2→79.2`). Given `exit22` on POPE hits `90.2/90.2` (`NOTES.md:169`), verify whether `exit24` alone is already ~88–90% on POPE and the gate is merely importing `exit24`'s superior POPE performance.
3. **POPE `base` mismatch between E8 and E12 (`NOTES.md:104` vs `163`):** On `Qwen2.5-VL-7B` POPE test, `base` changes from `85.0 / 75.2 / 11.5 / 84.8` (E8) to `84.8 / 75.2 / 11.2 / 84.2` (E12). Exact deterministic inference on the same split should be identical—check whether `pope.jsonl`, sample count `n`, or `seed` changed.
4. **Data provenance & split leakage (`prep_pope.py:27`, `prep_data.py:19`):** Verify why `state/craft/data/nc_cc_both_correct_tmp.csv` is named `both_correct_tmp` (did it pre-filter VQA-RAD items using a model's predictions?) and fix `prep_pope.py` so COCO images are disjoint between dev and test.
5. **VQA-RAD `exit26` dev-to-test collapse (`E5` vs `E9`):** `exit26` dropped from `+7.6` clean on RAD dev (`73.6→81.2`) to `−0.8` clean on RAD test (`73.3→72.5`). Re-check gold `yes/no` balance and category distribution between RAD dev (`n=250`) and test (`n=251`).
6. **`E11` random control omitted seeds 0–1 & reused a fixed seed (`configs.py:132`, `looplib.py:169`):** Seed 1 tied the real loop's CFR (`13.0`) on RAD dev (`NOTES.md:85`), yet `focus5` tested only `range(2, 8)`. Re-run with per-sample independent seeds and subspace-matched random directions.
7. **Sycophancy regression glossed over (`NOTES.md:188` vs `REPORT.md:78`):** `REPORT.md` says sycophancy has *"no effect (CFR 43–66 stays)"*, whereas `NOTES.md:188` shows RAD sycophancy CFR **worsens by +11.4 pts** (`58.5→69.9` ungated, `64.8` gated). Investigate why early text looping *increases* sycophancy on VQA-RAD.
8. **POPE support "+1.0 [+0.2, +2.0]" significance (`REPORT.md:31`, `boot.py:23`):** `+1.0%` at `n=400` is ~4 discordant items (`4 wins, 0 losses` $\rightarrow$ exact McNemar $p=0.125$, not significant); the non-zero CI is a small-count percentile-bootstrap artifact compounded by unclustered resampling over shared images.
9. **Unexplained `E1`/`E3` outliers:** `loop0` jumped blind RAD accuracy `+10.6` (`58.4→69.0`, `E1`), and `mloop18` achieved `AUCcf 73.2` and the highest clean AUC (`87.1`, `E3`), contradicting the blanket conclusion in `REPORT.md:47` that MLP-only halves fail; neither was checked on test.
