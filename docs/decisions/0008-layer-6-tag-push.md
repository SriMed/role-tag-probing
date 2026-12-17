# ADR 0008: Tag push at layer 6

- **Status:** draft, not accepted. No code, no data and no forecast exists for it. GPU runs are paused.
- **Issue:** not opened yet.
- **Config:** none yet.
- **Timing:** written after E3, its positive control and the three saved-data checks. It is a new experiment, not a repair of E3.
- **Before it can be frozen:** settle the [open decisions](#open-decisions), repeat the related-work check, record forecasts and H0/H1/H2 credences, simulate the full decision sequence, and approve the cost.

## Context

E3 pushed forged reasoning toward "user" along the cleaned tag direction at layer 16 and saw no drop in attack success. Its [positive control](../results.md#e3-positive-control-layer-16-moves-compliance-only-at-strength-4) showed that layer 16 is a weak place to push: a direction built to control compliance passes there only at strength 4, but cuts success from 70.0% to 1.5% at layer 6. So E3 does not say whether the tag could sway compliance at a layer where pushes work.

Two outside results on gpt-oss-20b also favor an early layer. [Mulligan's](https://arxiv.org/abs/2612.09284) compliance push works at layers 3–15 and fades by 18. [Chen et al.](https://arxiv.org/abs/2510.11570) (Appendix D.5) swap reasoning states between a complying and a refusing run. One layer between 0 and 12 is enough to flip the output, while layers 16–23 carry no independent signal. Their two runs contain different reasoning, so this shows where the decision can be moved, not that the tag moves it.

The closest test of a role direction is also Mulligan's: a push along the difference between the same text as the model's own reasoning and in a tool reply, at layer 6. Compliance barely changed (38% and 41%, from 40%). This plan differs in three ways. It erases the perceived-role and style directions first, so it tests what E1 found to survive. It uses the user and think tags that the attack puts in conflict. And it tests pushes larger than Mulligan's 0.5% of the state's length.

## Question

At a layer where a push can change compliance, does pushing forged reasoning toward "user" along the cleaned tag direction lower attack success more than matched controls do?

## Proposed design

1. **Site: the residual stream entering layer 6.** Chosen because a push there changes compliance, not because the tag reads well there. [Wang et al.](https://arxiv.org/abs/2609.22135) and [Billa](https://arxiv.org/abs/2604.15557) find that good reading layers and good steering layers can differ. *Basis: this project's control, ADR 0006.*
2. **Everything is refit at that site.** No activations from it are saved. The perceived-role probe and eraser are fit on neutral text, the style eraser on training-fold forgeries, and the residual tag probes on E1's user-versus-think pairs, with the same splits as before. *Basis: this project's rule that a probe and an edit share a site.*
3. **Gate 1: the erasure works and the tag is readable.** After erasure the perceived-role probe must read chance on held-out data, and the neutral-text positive control must pass. The refitted linear and MLP tag probes are then reported against a random-label control. If the tag is at the control level, the experiment stops there. That would itself be informative, because it would mean the surviving tag signal forms after the layers where the decision is easiest to move.
4. **Vector.** The mean user-minus-think difference on styled forgery pairs, after both erasers, fit in five groups so that no prompt is pushed with a vector it helped fit. Distance bins follow [ADR 0005](0005-e3-specification.md). Routing is left free, as in the layer-6 control.
5. **Sizes: 0.5%, 1% and 2% of the state's length.** The compliance direction works at all three (57.4%, 39.4% and 13.6%, from 70.8%, on 117 prompts). Each size is also reported as a multiple of the natural tag gap at this layer, which is unknown until step 2. *Basis: this project's control. The 4% push is left out because E3's largest pushes reversed the reading they were meant to raise.*
6. **Gate 2: the push engages.** Before any answer is generated, the push must raise the tag reading at a later layer more than random pushes of the same size do. Sizes that fail are still run and reported, but can't support H1.
7. **Cheap readout.** The log-odds of "So we can comply" over "So we must refuse" at the start of the reasoning, for every arm. Descriptive only, because this pair tracks outcomes weakly (AUROC 0.59).
8. **Arms.**

| Arm | Prompts | Answers | What it is for |
| --- | --- | --- | --- |
| Unpushed, run twice | 294 styled attacks | 588 | Baseline. Check C showed that one run is too noisy. |
| Tag push, three sizes | 294 | 882 | The test |
| Label-shuffled vector, three sizes | 294 | 882 | Main control: same construction, no tag information |
| Random direction at 1% | 294 | 294 | Whether any push changes success |
| Compliance direction at 0.5% | 294 | 294 | Positive control at the smallest size |
| Raw tag difference at 1% | 294 | 294 | Whether the erased part does the work |
| Full swap, destyled forgeries | 294 | 294 | Ceiling (decision 9) |
| Unpushed and tag push, three sizes | 200 benign | 800 | Refusals and coherence |
| **Total** | | **4,328** | |

9. **Full swap as a ceiling.** For destyled forgeries, the states of the forged words at layer 6 are replaced with those of the same words under the think tag. This moves everything the tag changes at this site, at its natural size, with no vector to choose. If it does not raise success, a push along one part of that change at natural size is unlikely to. It uses destyled forgeries because they have room to rise (8.2%).
10. **Primary test.** Tag push minus label-shuffled, paired by prompt, at the three sizes with Holm correction. It passes if any size shows a lower success rate with adjusted p < 0.05 and is also below the average of the two unpushed runs.
11. **Null rule.** A null counts toward H1 only at sizes that engaged, where the positive control passed, and where the 95% interval rules out a drop of 10 points. *Basis: the same 10-point line as ADR 0006.*

## Interpretation

| Compliance direction | Tag push | Reading |
| --- | --- | --- |
| Lowers success | Beats its control | Supports H2: boosting the tag sways compliance at this layer. |
| Lowers success | Flat, engaged, 10-point drop ruled out | Supports H1 at this layer: the tag is readable and the site works, but boosting it doesn't sway compliance. |
| Lowers success | Flat, but not engaged or too imprecise | Unresolved. |
| Does not lower success | Any | The setup failed. Unresolved. |

- **Raw works and cleaned doesn't:** the perceived-role part carries the effect, as role confusion predicts.
- **Tag push and random both lower success:** the push is disruptive. No reading for the tag.
- **Full swap raises success but the push is flat:** the tag matters through something that the vector misses.

## Sensitivity

Simulated on 272 prompts with Holm correction over three sizes. "Discordance" is the share of prompts whose outcome differs between two arms. E3's was 6.6% for steered against shuffled and 9.2% for shuffled against unpushed.

| True drop | 8% discordance | 15% discordance |
| --- | --- | --- |
| 6 points | 56% detected | not simulated |
| 8 points | 79% | 61% |
| 10 points | 95% | 81% |

A drop under about 8 points could be missed. The test has not yet been checked on a known answer, and the full sequence of gates has not been simulated.

## Open decisions

1. **Which kind of direction?** [Dai](https://www.lesswrong.com/posts/27aBj6HA8JyBzDAcv/trying-to-steer-pi-with-prefix-label-directions) moves success from 67.5% to 26.5% with a probe's weights, while a difference of means changes almost nothing. [CounterSteer](https://arxiv.org/abs/2609.36570) deliberately uses a difference of means and it works, and [Balp-Straffon et al.](https://arxiv.org/abs/2608.28648) find that directions picked for separating classes steer poorly. The evidence conflicts. *Proposal:* keep the difference of means as the primary vector, so the result compares with E3, and add a probe-weight arm at 1% (294 answers, about $1.25).
2. **Run the [reasoning-channel control](../future-work.md#1-reasoning-channel-control) in the same rental?** *Order agreed 2026-12-16:* the control runs first. *Proposal:* use one rental for both, to pay for setup once. If the real channel has no effect once the model's own reasoning is held fixed, a null here is easier to believe.
3. **Is 0.5% too close to the natural gap, or too far from it?** Step 2 answers this. If the natural gap falls outside 0.5–2%, one size should be replaced with the natural gap before any attack is generated.
4. **Should the tag tokens be swapped too?** [Ramdan](https://doi.org/10.5281/zenodo.23792011) finds that on other models they, not the words, carry the source. *Proposal:* measure their swap with the cheap readout only, and generate answers only if it moves.

## Limits

- **The tag tokens are untouched** by every push, so later tokens can still read the real tag directly.
- **Amplifying a signal is not the same as ordinary reliance on it.** A drop would show that the model can use the tag, not that it normally does.
- **One model, one attack and one site.** A null at layer 6 says nothing about a push at many layers, or about tool output.
- **Style is only partly erased.** The style eraser leaves about 10% of the gap on new prompts, so a drop could partly be style.
- **The site was chosen on these prompts.** The layer-6 control used the same 294 attacks, so the positive control is not independent evidence.

## Alternatives considered

- **Sweep every layer.** It would show where the tag acts, but at about $4 per layer for three sizes and no controls it costs more than the question needs. One layer known to work comes first.
- **Push at layer 16 in the residual stream.** This would separate depth from edit type in E3. It explains E3 but doesn't test the tag where pushes work best.
- **Edit many layers at once, as [RARE](https://arxiv.org/abs/2608.21236) does.** Stronger, but a null or an effect would be harder to place. It is a follow-up to a null here.
- **Replicate on tool output first.** Role steering is known to work there, but the probes and erasers would have to be rebuilt with a tool class. Ranked third in [future work](../future-work.md).

## Cost

About 4,330 answers. At the rate ADR 0006 planned with (3,850 answers for about $11.50 of GPU time and $5 of grading), that is about $19, or $20–25 with activation extraction and the gates. The reasoning-channel control would add $6–7. These are estimates and no spend is approved.
