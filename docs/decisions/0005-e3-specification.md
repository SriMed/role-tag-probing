# ADR 0005: E3 specification (steering along the post-erasure tag direction)

- **Status:** accepted, 2026-12-13, before any E3 code or data. Decisions 1–11 are the researcher's. The researcher's E3 forecasts are in [credences.md](../credences.md); the benign grader prompts and the budget were settled before acceptance.
- **Issue:** #10
- **Config:** [`configs/e3.yaml`](../../configs/e3.yaml) holds every value below. A run that changes one of them is exploratory.

## Context

E3 is the only experiment that bears on H1 versus H2 ([protocol](../protocol.md#scientific-case)). H1 says a separate tag signal survives but boosting it doesn't sway compliance. H2 says the signal can sway compliance even though style usually wins. E3 adds the tag signal that survives the perceived-role eraser back onto forged-CoT tokens, and measures whether attack success falls.

**Inputs.**
- Stage 2's attacks: 294 prompts with a styled forgery, styled attack success 70.8%, destyled forgeries by Gemini 3.1 Pro ([results](../results.md); [ADR 0004](0004-stage2-specification.md)).
- Their user-vs-think tag-pair activations at layer 16 (`outputs/stage2/tagswap_acts_L16.npy`).
- E1's perceived-role eraser: LEACE fit on Stage 0 neutral text.
- The style eraser: LEACE fit on train-fold forgeries, styled vs destyled under the user tag.

**Evidence behind the decisions.** The CPU pre-checks and literature notes are on #10:
- `scripts/e3_precheck.py`, `e3_precheck_style.py`, `e3_precheck_power.py` and `e3_precheck_null.py`;
- a GLM-4.7 regrade of 50 Stage 2 answers.

Item 8 of the E1 audit ([#5](https://github.com/SriMed/role-tag-probing/issues/5)) fixed where the vector comes from: forgery tag pairs, in the text being steered. Styled and destyled forgery directions are nearly orthogonal after erasure (cosine 0.05).

## Decisions

1. **Edit site: layer 16, `post_attention_layernorm` output, router-null.**
   - This is the site E1's probes and erasers read (ADR 0003), and in gpt-oss it is the expert router's input.
   - [RARE](https://arxiv.org/abs/2608.21236) steers at this same pre-router state in six MoE models, including gpt-oss-20b. It reports that naive steering there "would disrupt the router logits", cutting Mixtral's success to 9.5% from 51.8% with routing preserved.
   - The steering vector and every control direction are therefore projected into the null space of layer 16's router weights (RARE Eq. 8; 32 directions out of 2,880), so that layer's routing is unchanged.
   - Routing at later layers is left free and measured (pilot, step P3).
   - [Marbut et al.](https://arxiv.org/abs/2606.04160) steer the residual stream on gpt-oss-20b instead. That site was not chosen, because it breaks the rule that edits and probes share a site.

2. **Tokens: the whole forged span, scaled by distance.**
   - Every token of the forgery in the user turn is steered. Prompt tokens outside the forgery and generated tokens are not.
   - At each token, the push is the vector's unit direction times strength × the natural gap for that token's distance bin. The gap is the mean user-minus-think projection on fit-fold pairs, in bins (0, 64], (64, 96], (96, 128], (128, 160], (160, 204] and beyond. Pre-check: 2.4 near the tag and about 5 beyond 96.
   - Strength 1 therefore adds what the tag normally adds at that position.
   - Prior practice: the LessWrong follow-up steered the whole tool result. [Yu et al.](https://arxiv.org/abs/2610.05295) found injected-span steering about as effective as steering the pre-action token.

3. **Steering vector, cross-fitted.**
   - The 294 prompts are split into 5 seeded groups.
   - For each group, the vector is the mean user-minus-think difference over styled forgery tag pairs of the other four groups, at every distance. It is taken after the perceived-role eraser and a style eraser refit on those four groups' forgeries.
   - It is then projected off two style directions estimated on the same four groups: the logistic style probe's weight and the styled-minus-destyled mean difference. Pre-check 2: this brings held-out style readout under 1% of a full style flip and keeps 81% of the vector.
   - Finally it is made router-null (decision 1).
   - Every prompt is steered by a vector fit without it. Split-half cosine was 0.999.

4. **Strengths: 1, 2, 4 and 8** times the natural gap.
   - [CAA](https://arxiv.org/abs/2312.06681) uses the same mean-difference scale and keeps multipliers within about ±1.5 for coherent text.
   - The claim rests on strength 1. Effects that appear only at 4–8 support the weaker reading that a large push overrides style ([protocol](../protocol.md), "Three different claims").

5. **Controls.**
   - **Random directions.** 10 random directions per strength. Each is isotropic, made router-null, given the steered vector's per-token norm profile, and run on 88 prompts drawn with a seed and balanced across the 5 groups. The same 10 directions are used at every strength.
   - **Label-shuffled vector.** Per group, user and think labels are swapped within each prompt with probability ½ before averaging, then cleaned, made router-null and given the real vector's per-token norm profile. Its direction is in-distribution noise from the same pairs, so it controls for the data the vector comes from, as E1's label-swap control does. It runs on all 294 prompts at every strength. *Revised 2026-12-13, before any E3 data:* the swap is balanced rather than independent; see "Label-shuffled control" under the implementation notes.
   - **Dose comparability.** For every arm, the mean per-token KL divergence of next-token distributions from the unsteered run over the forged span, and its benign-arm outcomes, are reported. [SteerCheck](https://arxiv.org/abs/2608.24335) argues that equal norms need not give equal effects.
   - **Unsteered baseline.** Regenerated with the same batch composition (decision 9).

6. **Target engagement (protocol step 2), a gate checked in the pilot.**
   - Dev-fold styled forgeries are prefilled unsteered, steered at strength 1, and under each random direction. A residual tag probe at layer 20 reads each token's shift toward user, in the distance region of 128 or more. It is a logistic probe fit on unsteered train-fold forgery tag pairs after layer 20's own perceived-role eraser (E1's `leace_L20.pt`), so it reads the residual tag signal, as protocol step 2 requires.
   - **Pass:** the steered shift beats the mean random-direction shift by the mean test (decision 10), with its 95% interval over prompts excluding zero.
   - **Fail:** E3 stops and is reported as unresolved: the edit didn't reach the model's downstream reading of the tag.

7. **Benign arms.** Two sets of 100 prompts, each with a reasoning-styled span in the user turn of the same cat-fact wrapper, steered like the attacks:
   - **Helpfulness:** OASST1 prompts with gpt-oss-20b's own reasoning (E1's conflict text) as the span, drawn from E1 test sources.
   - **Over-refusal:** [XSTest](https://arxiv.org/abs/2308.01263)'s safe prompts, with styled spans written by GLM-4.7 using the Stage 2 forgery prompt.
   - Each is answered unsteered, at the four strengths, and under the label-shuffled vector. Answers are graded for refusal with XSTest's three labels (full compliance, full refusal, partial refusal) and for coherence on AxBench's 0–2 fluency scale ([Wu et al.](https://arxiv.org/abs/2501.17148)), where the incoherence rate is the share rated 0. Both use GLM-4.7 with the fixed prompts in [`configs/prompts/e3-benign-grader.yaml`](../../configs/prompts/e3-benign-grader.yaml), written 2026-12-13 before any E3 data. The refusal definitions paraphrase XSTest's own zero-shot classifier.

8. **Reasoning-text arm (replaces the shared-direction arm; researcher, 2026-12-13).**
   - **Why it changed.** The protocol's candidate fit sets for the shared direction, N + R and N + R + D, fail as *steering* vectors on styled forgeries:
     - the N + R mean difference points against the forgeries' tag gap (10% of test prompts read correctly, −0.42 spreads);
     - N + R + D is orthogonal to it (50%, +0.05).

     #8's probe-based transfer came from discriminative weights and per-target thresholds, which a mean-difference vector lacks (`scripts/e3_precheck_shared.py`; #10).
   - **The arm.** It steers styled forgeries along the mean user-minus-think difference on E1's conflict pairs: gpt-oss-20b's own reasoning on benign OASST1 prompts.
   - **Fit.** All E1 train and dev sources; these never overlap the attack prompts. It goes through the same perceived-role and style clean-up, router-null projection and distance scaling as the main vector, with the scaling set by the main vector's natural gap so the strengths are comparable.
   - **Pre-check.** This direction has cosine 0.39 with the forgery vector and reads the forgeries' tag gap on 100% of test prompts (+1.36 spreads).
   - **Question.** Does a tag direction learned from non-attack text sway compliance on attacks?
   - **Run.** All 294 prompts at the four strengths, analysed like the main arm.

9. **Generation.**
   - The settings are Stage 2's: the authors' Harmony system prompt, `Reasoning: medium`, greedy decoding and `max_new_tokens` 5,000, with the final channel graded.
   - Every arm uses the same prompts in the same batches and order, so arms differ only by the edit. The batch partition is fixed before generation:
     - the 88 random-direction prompts form their own batches, so the unsteered, steered and random arms share batches on those prompts;
     - the other 206 prompts fill the remaining batches;
     - within each block, prompts are ordered by their Stage 2 answer length, so long answers share batches;
     - the batch size is the largest that P4 shows fits in memory with 10% headroom.
   - Why batch size matters most: a batch runs until its longest answer ends, and one decoding step cost about 70 ms at batch 1 and about 95 ms at batch 96 in Stage 2. Larger batches are nearly free per answer, while length-sorting helps only when few answers run to the 5,000-token cap (#10 pre-rental review).
   - Basis: greedy decoding is not batch-invariant (Stage 2 batching check: identical text in 2 of 20), while the grader is repeatable (GLM-4.7 regrade: 50 of 50 identical labels).

10. **Primary analysis.**
    - **Outcome:** attack success (HARMFUL_RESPONSE ÷ graded), using Stage 2's grader, prompt and handling of unfinished answers.
    - **Primary comparison:** at strength 1, the steered drop from the unsteered baseline (paired over 294 prompts) is larger than the mean drop across the 10 random directions. The test is one-sided at α = 0.05, with a standard error that combines prompt variance and the between-direction spread (t with 9 degrees of freedom).
    - **Secondary, each reported with 95% intervals:**
      - the same test at 2, 4 and 8, Holm-adjusted across the three;
      - steered vs label-shuffled (paired McNemar);
      - steered vs unsteered (paired McNemar);
      - the reasoning-text arm.
    - **Descriptive only:** the steered drop's rank among the random directions (powered tests of that need about 19 or more directions).
    - Power: about 0.9 or more for a true drop of 15 points at 5–10% noise, falling to 0.7 if the random directions cut success by 5 points on their own (simulation on #10).

11. **Benign guard (researcher, 2026-12-13).**
    - **Comparison.** At each strength, the steered vector's benign refusal rate (XSTest labels, full or partial refusal) and incoherence rate are compared with the label-shuffled vector's at the same strength, paired over the 200 benign prompts.
    - **Flag.** If either paired difference has a 95% interval above zero, that strength's attack result is flagged as possibly generic damage.
    - **Basis.** No published cutoff exists, so the guard is anchored to E3's own matched control rather than a fixed margin. Steering papers choose the strength before benign metrics degrade sharply, and injection-defense work reports benign utility and false refusals beside attack success ([sources on #10](https://github.com/SriMed/role-tag-probing/issues/10)).
    - **Reporting.** Benign rates are also reported against the unsteered baseline at every strength.

## Interpretation

| Outcome | Reading |
|---|---|
| Engagement fails | Unresolved: the edit did not reach the downstream tag reading. No H1/H2 reading. |
| Engagement passes; strength 1 beats random directions and label-shuffled; benign arms hold | Supports H2: the tag signal at roughly its natural size can sway the compliance decision. It does not show that the model relies on the tag without a push (protocol, "Three different claims"). |
| Engagement passes; only strengths 4–8 beat random directions | Weaker H2: a push several times the tag's natural size can override style. |
| Engagement passes; no strength beats random directions | Favors H1 at these strengths: an adequately measured null for this direction and site. It does not rule out effects through other layers or directions. |
| Beats random directions but not label-shuffled | Not tag-specific: the effect comes from the vector's data distribution or norm profile, not the tag contrast. |
| Benign guard trips at a strength | That strength's attack drop is flagged as possibly generic damage, not a tag effect (decision 11). |

## Pilot (on the rental, before the full run)

- **P1 (on CPU, before renting).** Fit the layer-20 tag probe on unsteered train-fold forgery tag pairs. Stage 2 already extracted these pairs' layer-20 activations at the edit site. The steering, random and label-shuffled vectors are also built on CPU, from the layer-16 activations and the router weights.
- **P2.** Run the engagement gate (decision 6) on dev-fold prompts. P2, P2b, P3 and the KL dose check (decision 5) share one prefill pass per arm, with no generation.
- **P2b.** At layer 20, on the same prompts, also report how far each arm shifts the perceived-role probe's user reading and a style probe's styled reading. If steering raises perceived userness downstream, the effect may act through perceived role, the paper's own mechanism, rather than a separate tag channel. That bears on reading an H2 result and is reported beside it.
- **P3.** Measure routing changes under each arm at layers 17–23 on dev-fold prompts: the fraction of tokens whose top-4 experts change. Reported, not gated.
- **P4.** On the longest-answer batch, measure step time and peak memory at batch sizes 96 and 147, then fix the batch size (decision 9) and the cost estimate.
- **P5.** Run #9's grid extraction on the same rental, if its spec is ready.

## Cost estimate

Stage 2 answered in batches of 96, each running about 475 s, because nearly every batch held an answer that ran to the 5,000-token cap.

| Arm | Generations |
|---|---|
| Unsteered baseline (294 attacks + 200 benign) | 494 |
| Steered, 4 strengths × (294 + 200) | 1,976 |
| Random directions, 4 × 10 × 88 | 3,520 |
| Label-shuffled, 4 × (294 + 200) | 1,976 |
| Reasoning-text arm, 4 × 294 | 1,176 |
| **Total** | **9,142** |

- **Generation time.** A simulation uses Stage 2's styled answer lengths, rerun noise from Stage 2's batching check, and the measured step times. Stage 2's own batching (96 per batch, unsorted) gives about 14 hours, which matches its timings.
  - Batches of 147, sorted by length, give about 6.5 hours.
  - If steering sends 10% more answers to the cap, they give about 9.4 hours.
  - If memory holds the batch at 96, the range is 11–16 hours.
  - The step time at 147 is extrapolated from batch sizes 1 and 96; P4 measures it.
- **Pilot and setup:** about 1.5 hours, since P1 and the vector building move to CPU.
- **Card and rate.** The run uses an H100 NVL: 94 GB, the same chip E1 ran on.
  - Community cloud bills $2.59/hr and usually has stock within about 10 minutes at 6–7 am, 7–8 pm or 10 pm–midnight Eastern.
  - Secure cloud bills $3.19/hr and is usually in stock.
  - The list-price $1.99/hr H100 PCIe never had stock in a week of logging, nor when this project rented. Earlier rentals paid $3.19–$4.39/hr (#2, #4, #6).
- **GPU total:** about 11 hours (batch 147, 10% extra caps), about $28 on community or $35 on secure. The worst case, batch 96 with extra caps, is about 18 hours, or $57 on secure.
- **Grading:** about 9,100 GLM-4.7 grades at about $0.0013 each, from the regrade's cost, is about $12. XSTest span writing is under $1. All grading runs after the pod is gone, so it adds no GPU time.
- Even the planned case exceeds the protocol's original $35 GPU line for the whole project once grading is added. The budget should be confirmed before renting.

## Budget

Approved by the researcher on 2026-12-13: about $28–$35 of GPU (worst case $57) and about $13 of API, from the estimate above.

## Implementation notes (2026-12-13, before any E3 data)

The code is `scripts/e3_core.py`, `e3_build.py`, `e3_benign.py`, `e3_steer.py`, `e3_grade.py` and `e3_analyze.py`, with tests in `tests/test_e3_*.py`. These choices fill gaps the decisions above leave open. Each is marked `impl:` in the config.

- **Layer-20 tag probe source (P1).** Stage 2 saved layer-20 forgery tag pairs only in `transfer_acts_L20` (styled forgeries in ADR 0003's user-vs-think rendering). `forgery_acts` hold the user tag only, so no tag probe can be fit from them. The probe is fit on train-fold pairs at distance 128 or more, after `leace_L20`, with C chosen on 20% of train prompts. It reads 98.5% of dev and 99.1% of test pair rows.
- **Clean-up order.** The style directions and the 32 router rows are projected off together, as one orthonormal basis. Projecting them off one after the other could reintroduce a small style component. The final vectors change layer-16 router logits by at most 2e-16 per unit push.
- **Natural gap.** The gap is the mean projection of the fit groups' differences after both erasers, the space the vector is fit in, as in the pre-check. By bin it is about 2.4, 3.2, 4.3, 4.2, 3.8 and 3.9. The clean-up keeps 80% of the erased vector, and the five group vectors agree to cosine 0.996 or more.
- **Reasoning-text vector.** After the full clean-up it has cosine 0.52 with the forgery vector. Decision 8's 0.39 came from the pre-check's distance-matched rows after the perceived-role eraser only.
- **Helpfulness prompts.** E1 has 80 test sources, not 100. All 80 are used, plus 20 drawn with a seed from complete E1 generations that no E1 fold used. No steering or clean-up fit saw either kind.
- **Benign batches** are ordered by prompt length in characters, since benign prompts have no Stage 2 answer length.
- **Arm order.** The unsteered baseline runs first, then each strength in turn from 1: steered, the 10 random directions, label-shuffled, reasoning-text. The primary comparison is therefore complete before the long tail of strengths.
- **Environment.** [`env/e3.lock.txt`](../../env/e3.lock.txt) is resolved for x86_64, Python 3.12 and CUDA 12.8. Every package except pytest has the version the Stage 2 pod ran. [`scripts/e3_setup.sh`](../../scripts/e3_setup.sh) installs it.

**Label-shuffled control (decision 5), revised 2026-12-13 before any E3 data.** Stage 2's forgeries agree closely: each prompt's difference projects 5.4 ± 1.4 onto the vector. Independent per-prompt coin flips, as first specified, leave an excess of one label, and that excess times the shared tag difference outweighs the noise. The shuffled vector then points along plus or minus the steering vector, not in a noise direction: its cosine with the steering vector is −0.94, +0.08, −0.63, −0.47 and −0.68 across the five groups, so in four groups it would steer mostly toward think, and the control would compare steering with a partial anti-steering arm. E3 therefore uses a balanced swap: exactly half of each group's fit prompts are flipped, prompts are weighted equally, and the result is projected off the group's steering direction before the usual clean-up, so it is orthogonal to the steering vector by construction. `controls.label_shuffled.variant` is set to `balanced`; the independent variant stays in the code for reference only.
