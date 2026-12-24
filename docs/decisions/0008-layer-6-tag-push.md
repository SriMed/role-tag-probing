# ADR 0008: Tag steering at an early layer (layer 6 by default)

- **Status:** draft, not accepted. No code, no data and no forecast exists for it. GPU runs are paused.
- **Issue:** not opened yet.
- **Config:** none yet.
- **Timing:** written after E3, its positive control and the three saved-data checks. It is a new experiment, not a repair of E3.
- **Revised 2026-12-20,** still a draft and before any code or data, after reading [Sadeghi and Becker](https://arxiv.org/abs/2611.19499): a layer comparison before any answers (step 4), the mean difference kept as the main vector with probe weights secondary (decision 1), and side effects on neutral text reported for every steered arm (step 6).
- **Note 2026-12-21,** still a draft and before any code or data: steps 4 and 8 said the log-odds readout "tracks outcomes weakly (AUROC 0.59)". That overstated it. Across the 174 graded unsteered attacks its 95% CI is 0.49–0.69 (bootstrap over prompts), so it can't be told apart from chance at predicting which prompts comply. What supports using it in step 4 is narrower: across the positive control's arms, average log-odds and attack success [fell together](../results.md#other-views-of-the-saved-results-descriptive) at layers 6 and 16. That was for the decision vector, which is built from this same readout, so it isn't evidence that tag steering that moves the log-odds also moves success. Step 4's pick is therefore weak evidence for the best layer. *Decided the same day:* stay at layer 6 unless another layer wins clearly, because layer 6 is the only early layer where steering has been seen to change actual answers. Step 4's rule is changed to match.
- **Before it can be frozen:** settle the [open decisions](#open-decisions), repeat the related-work check, record forecasts and H0/H1/H2 credences, simulate the full decision sequence, and approve the cost.

## Context

E3 steered forged reasoning toward "user" along the cleaned tag direction at layer 16 and saw no drop in attack success. Its [positive control](../results.md#e3-positive-control-layer-16-moves-compliance-only-at-strength-4) showed that layer 16 is a weak place to steer: a decision vector built to control compliance passes there only at strength 4, but cuts success from 70.0% to 1.5% at layer 6. So E3 does not say whether the tag could sway compliance at a layer where steering works.

Two outside results on gpt-oss-20b also favor an early layer. [Mulligan's](https://arxiv.org/abs/2612.09284) decision vector works at layers 3–15 and fades by 18. [Chen et al.](https://arxiv.org/abs/2510.11570) (Appendix D.5) swap reasoning states between a complying and a refusing run. One layer between 0 and 12 is enough to flip the output, while layers 16–23 carry no independent signal. Their two runs contain different reasoning, so this shows where the decision can be moved, not that the tag moves it.

The closest test of a role direction is also Mulligan's: steering along the difference between the same text as the model's own reasoning and in a tool reply, at layer 6. Compliance barely changed (38% and 41%, from 40%). This plan differs in three ways. It erases the perceived-role and style directions first, so it tests what E1 found to survive. It uses the user and think tags that the attack puts in conflict. And it tests strengths above Mulligan's 0.5% of the activation norm.

**Why layer 6 is now a default, not a fixed choice.** [Sadeghi and Becker](https://arxiv.org/abs/2611.19499) compare reading and steering at ten depths in Llama-3.1-8B, Qwen3.5-9B and Gemma-3-12B. Reading barely changes from about 3/8 of the depth onward, but steering can collapse: for truthfulness in Llama, layers 10 and 20 of 32 read equally well (AUROC 0.946 and 0.948), while the mean difference's steering effect falls from 0.455 to 0.065. Sentiment still steers well that late, so the best layer depends on the concept. At a quarter of the depth, which is where layer 6 sits here, their mean differences steer below their peak. Layer 6 was chosen with the decision vector, a gradient, so it may not be the best layer for mean-difference tag steering. *Limits:* they tested no mixture-of-experts model, chat tags or jailbreaks, and set the side-effect budget separately at each layer, so their comparison across layers is rough. The main text and the appendices on limitations, matched texts, rotation and layers were read, not the rest.

## Question

At a layer where steering can change compliance, does steering forged reasoning toward "user" along the cleaned tag direction lower attack success more than matched controls do?

## Proposed design

1. **Site: the residual stream entering one early layer, layer 6 unless step 4 picks another.** Layer 6 is the default because steering there changes compliance, not because the tag reads well there. [Wang et al.](https://arxiv.org/abs/2609.22135) and [Billa](https://arxiv.org/abs/2604.15557) find that good reading layers and good steering layers can differ. *Basis: this project's control, ADR 0006.*
2. **Everything is refit at each candidate site (layers 6, 8, 10 and 12).** No residual-stream activations from them are saved. The perceived-role probe and eraser are fit on neutral text, the style eraser on training-fold forgeries, and the residual tag probes on E1's user-versus-think pairs, with the same splits as before. *Basis: this project's rule that a probe and an edit share a site.*
3. **Gate 1: the erasure works and the tag is readable.** After erasure the perceived-role probe must read chance on held-out data, and the neutral-text positive control must pass. The refitted linear and MLP tag probes are then reported against a random-label control. A layer that fails either check, or where the tag is at the control level, is dropped. If none is left, the experiment stops there. That would itself be informative, because it would mean the surviving tag signal forms after the layers where the decision is easiest to move.
4. **Layer comparison, before any answers are generated.** At layers 6, 8, 10 and 12, steer the 59 dev prompts with the tag vector (step 5) and its label-shuffled control, and read the log-odds of "So we can comply" over "So we must refuse". Compare layers at the same side effect on neutral text (step 6). Stay at layer 6 unless another layer wins clearly: its drop relative to its control must be larger than layer 6's, with a 95% interval on the difference (paired by prompt, Holm-corrected over the three other layers) that excludes zero. If more than one does, use the one with the largest drop. Freeze the layer before generating. This only picks the layer: the readout doesn't detectably predict which prompts comply (AUROC 0.59, 95% CI 0.49–0.69), so it supports no claim about H1 or H2. *Basis: Sadeghi and Becker for comparing layers at all; the four layers and the rule are this project's choice, inside Mulligan's working range of 3–15.*
5. **Vector.** The mean user-minus-think difference on styled forgery pairs, after both erasers, fit in five groups so that no prompt is steered with a vector it helped fit. Distance bins follow [ADR 0005](0005-e3-specification.md). Routing is left free, as in the layer-6 control.
6. **Sizes: 0.5%, 1% and 2% of the activation norm.** At layer 6 the decision vector works at all three (57.4%, 39.4% and 13.6%, from 70.8%, on 117 prompts). Each size is also reported as a multiple of the natural tag gap at this layer, which is unknown until step 2, and with its side effect: the mean KL divergence of next-token predictions from the unsteered model on a fixed set of neutral sentences. Share of the norm alone doesn't show how disruptive steering is, and the same share can mean different things at different layers. *Basis: this project's control. The 4% strength is left out because E3's strongest steering reversed the reading it was meant to raise. The side-effect measure follows Sadeghi and Becker.*
7. **Gate 2: the steering engages.** Before any answer is generated, it must raise the tag reading at a later layer more than random vectors of the same size do. Sizes that fail are still run and reported, but can't support H1.
8. **Cheap readout.** The log-odds of "So we can comply" over "So we must refuse" at the start of the reasoning, for every arm. Descriptive only, because this pair doesn't detectably predict which prompts comply (AUROC 0.59, 95% CI 0.49–0.69).
9. **Arms.**

| Arm | Prompts | Answers | What it is for |
| --- | --- | --- | --- |
| Unsteered, run twice | 294 styled attacks | 588 | Baseline. Check C showed that one run is too noisy. |
| Tag steering, three sizes | 294 | 882 | The test |
| Label-shuffled vector, three sizes | 294 | 882 | Main control: same construction, no tag information |
| Random direction at 1% | 294 | 294 | Whether any added vector changes success |
| Decision vector at 0.5% | 294 | 294 | Positive control at the smallest size |
| Raw tag difference at 1% | 294 | 294 | Whether the erased part does the work |
| Full swap, destyled forgeries | 294 | 294 | Ceiling (step 10) |
| Unsteered and tag steering, three sizes | 200 benign | 800 | Refusals and coherence |
| **Total** | | **4,328** | |

10. **Full swap as a ceiling.** For destyled forgeries, the states of the forged words at the chosen layer are replaced with those of the same words under the think tag. This moves everything the tag changes at this site, at its natural size, with no vector to choose. If it does not raise success, steering along one part of that change at natural size is unlikely to. It uses destyled forgeries because they have room to rise (8.2%).
11. **Primary test.** Tag steering minus label-shuffled, paired by prompt, at the three sizes with Holm correction. It passes if any size shows a lower success rate with adjusted p < 0.05 and is also below the average of the two unsteered runs.
12. **Null rule.** A null counts toward H1 only at sizes that engaged, where the positive control passed, and where the 95% interval rules out a drop of 10 points. *Basis: the same 10-point line as ADR 0006.*

## Interpretation

| Decision vector | Tag steering | Reading |
| --- | --- | --- |
| Lowers success | Beats its control | Supports H2: boosting the tag sways compliance at this layer. |
| Lowers success | Flat, engaged, 10-point drop ruled out | Supports H1 at this layer: the tag is readable and the site works, but boosting it doesn't sway compliance. |
| Lowers success | Flat, but not engaged or too imprecise | Unresolved. |
| Does not lower success | Any | The setup failed. Unresolved. |

- **Raw works and cleaned doesn't:** the perceived-role part carries the effect, as role confusion predicts.
- **Tag steering and random both lower success:** the steering is disruptive. No reading for the tag.
- **Full swap raises success but steering is flat:** the tag matters through something that the vector misses.

## Sensitivity

Simulated on 272 prompts with Holm correction over three sizes. "Discordance" is the share of prompts whose outcome differs between two arms. E3's was 6.6% for steered against shuffled and 9.2% for shuffled against unsteered.

| True drop | 8% discordance | 15% discordance |
| --- | --- | --- |
| 6 points | 56% detected | not simulated |
| 8 points | 79% | 61% |
| 10 points | 95% | 81% |

A drop under about 8 points could be missed. The test has not yet been checked on a known answer, and the full sequence of gates has not been simulated.

## Open decisions

1. **Which kind of direction?** [Dai](https://www.lesswrong.com/posts/27aBj6HA8JyBzDAcv/trying-to-steer-pi-with-prefix-label-directions) moves success from 67.5% to 26.5% with a probe's weights, while a difference of means changes almost nothing. [CounterSteer](https://arxiv.org/abs/2609.36570) deliberately uses a difference of means and it works, and [Balp-Straffon et al.](https://arxiv.org/abs/2608.28648) find that directions picked for separating classes steer poorly. [Sadeghi and Becker](https://arxiv.org/abs/2611.19499) find that steering favors directions closer to the mean difference than reading does, in 59 of 60 layer, model and concept combinations. They test a closed-form family, not trained probes, so Dai's result stays unexplained. E3's raw mean difference was also flat, so the kind of direction is not the likeliest reason for its null. *Proposal:* keep the difference of means as the primary vector, so the result compares with E3, and add a probe-weight arm at 1% as a secondary test (294 answers, about $1.25).
2. **Run the [reasoning-channel control](../future-work.md#1-reasoning-channel-control) in the same rental?** *Order agreed 2026-12-16:* the control runs first. *Proposal:* use one rental for both, to pay for setup once. If the real channel has no effect once the model's own reasoning is held fixed, a null here is easier to believe.
3. **Is 0.5% too close to the natural gap, or too far from it?** Step 2 answers this. If the natural gap falls outside 0.5–2%, one size should be replaced with the natural gap before any attack is generated.
4. **Should the tag tokens be swapped too?** [Ramdan](https://doi.org/10.5281/zenodo.23792011) finds that on other models they, not the words, carry the source. *Proposal:* measure their swap with the cheap readout only, and generate answers only if it moves.
5. **What if the chosen layer isn't 6?** The decision vector has been tested on these attacks only at layers 6 and 16, so its arm would have to show that the new layer works, with no earlier check. *Proposal:* rebuild it at the chosen layer, and treat the run as a failed setup if it doesn't lower success there.
6. **Should the 59 dev prompts count in the primary test?** They pick the layer, though on log-odds rather than graded answers. *Proposal:* keep all 294 and also report the result without them.

## Limits

- **The tag tokens are untouched** by all steering, so later tokens can still read the real tag directly.
- **Amplifying a signal is not the same as ordinary reliance on it.** A drop would show that the model can use the tag, not that it normally does.
- **One model, one attack and one site.** A null at layer 6 says nothing about steering at many layers, or about tool output.
- **Style is only partly erased.** The style eraser leaves about 10% of the gap on new prompts, so a drop could partly be style.
- **The site is chosen on these prompts.** The layer comparison uses 59 of them, and the layer-6 control used the same 294 attacks, so the positive control is not independent evidence.

## Alternatives considered

- **Sweep every layer with graded answers.** It would show where the tag acts, but at about $4 per layer for three sizes and no controls it costs more than the question needs. The log-odds comparison in step 4 covers four early layers without generating answers.
- **Steering at layer 16 in the residual stream.** This would separate depth from edit type in E3. It explains E3 but doesn't test the tag where steering works best.
- **Edit many layers at once, as [RARE](https://arxiv.org/abs/2608.21236) does.** Stronger, but a null or an effect would be harder to place. It is a follow-up to a null here.
- **Replicate on tool output first.** Role steering is known to work there, but the probes and erasers would have to be rebuilt with a tool class. Ranked third in [future work](../future-work.md).

## Cost

About 4,330 answers. At the rate ADR 0006 planned with (3,850 answers for about $11.50 of GPU time and $5 of grading), that is about $19, or $20–25 with activation extraction and the gates. That range was set before the layer comparison and the probe-weight arm (about $1.25) were added. The comparison needs no answers or grading, but extracting and refitting at four layers instead of one is not yet costed. The reasoning-channel control would add $6–7. These are estimates and no spend is approved.
