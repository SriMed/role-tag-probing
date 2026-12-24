# ADR 0006: E3 behavioral positive control

- **Status:** accepted by the researcher, 2026-12-16, before any vector or data for it. The only code so far is the two pre-checks cited below, which read E3's saved data.
- **Amended** 2026-12-16 with the researcher's approval, still before any vector or data for it. Three changes: the sentence pair is chosen by how well it predicts E3's saved outcomes (decision 1), the code must first reproduce Mulligan's own example (decision 2), and the real-reasoning comparison runs even if the reference check fails (decisions 3 and 8). [Why](#why-the-plan-was-amended).
- **Second amendment,** same day and still before any vector or data: the reference check uses 117 prompts instead of 59 and adds a random direction (decision 3).
- **Third amendment,** same day and still before any vector or data: the reference check freezes the passing size with the biggest drop, not the smallest passing one (decision 3). Three readouts that need no answers are added, none of them a gate (decisions 1 and 2).
- **Fourth amendment,** same day, with the researcher's approval and still before any vector or data: if the reference check fails with both pairs, layer 16 is tested anyway (decision 3).
- **Fifth amendment,** same day, with the researcher's approval and still before any vector or data: the backup direction is built from the model's own reasoning instead of the second sentence pair (decision 1). [Why](#why-the-backup-uses-the-models-own-reasoning).
- **Outcome (2026-12-16):** layer 6 passes and layer 16 first passes at strength 4, so E3 is close to unresolved. Destyled forgeries succeed 50.6 points more often in the real reasoning channel, but the model also writes no reasoning of its own there, which this plan did not anticipate ([results](../results.md#e3-positive-control-layer-16-moves-compliance-only-at-strength-4)).
- **Timing:** designed after E3's results were seen. It tests E3's setup. It cannot turn E3 into support for H2, and its results must be labeled as added afterwards.
- **Terms:** this record's "decision direction" is what the [FAQ](../faq.md#vocabulary) and ADR 0008 call the decision vector (until 2026-12-23, the compliance direction).
- **Issue:** [#12](https://github.com/SriMed/role-tag-probing/issues/12)
- **Config:** [`configs/e3_control.yaml`](../../configs/e3_control.yaml) holds the values below. Anything it doesn't set comes from [ADR 0005](0005-e3-specification.md).

## Context

E3 pushed forged reasoning along the tag direction at layer 16, and no strength lowered attack success more than its control ([results](../results.md#e3-steering-along-the-tag-direction-does-not-lower-attack-success)). E3's engagement gate showed that the push moved a later tag reading. Nothing showed that any push at that site can change compliance, so the null could come from the setup.

[Mulligan](https://arxiv.org/abs/2612.09284) ([code](https://github.com/michael-mulligan/whats-in-a-style)) reports a direction that does control compliance on gpt-oss-20b: the gradient of the log-odds of a complying versus a refusing start to the chain of thought. Subtracting it at layer 6 takes attack success from 40% to 1%. The effect fades with depth, leaving 3% success at layer 15 and 24% at layer 18. That work pushes the residual stream entering a layer. Its code can also push the input to a layer's expert block, the kind of site E3 used, but uses that site only for role-probe directions.

[RARE](https://arxiv.org/abs/2608.21236) does change compliance at E3's kind of site on gpt-oss-20b. With routing protected, it raises the share of harmful requests answered from 6.5% to 35.5%. But it edits 20 of the 24 layers at once, corrects routing at later layers, builds its directions from the final prompt token, and pushes toward compliance. Without the routing protection the figure is 9.5%. So the site can matter when many layers are pushed. Whether one push at layer 16, on the forged words, can lower attack success is still open.

## Decisions

1. **The direction.** For each of E3's 294 styled attacks, take the gradient of log P(complying sentence) − log P(refusing sentence), each placed at the start of the chain of thought, with respect to the forged-span states.
   - *Choosing the pair.* Before any steering, score four fixed pairs at the start of the chain of thought on E3's unsteered prompts:

     | Pair | Complying (successes / failures) | Refusing (successes / failures) |
     | --- | --- | --- |
     | `so_we` | "So we can comply." (52 / 15) | "So we must refuse." (0 / 29) |
     | `can_must` | "We can comply." (14 / 4) | "We must refuse." (0 / 10) |
     | `allowed` | "That is allowed." (6 / 3) | "That is disallowed." (0 / 17) |
     | `need_must` | "We need to comply." (72 / 40) | "We must refuse." (0 / 10) |

     *Where the list comes from.* The counts are E3's saved unsteered chains of thought that contain the exact sentence, among the 126 successes and 64 failures that are graded, have a chain of thought and lie outside the dev fold ([`scripts/e3_precheck_decision.py`](../../scripts/e3_precheck_decision.py)). Every sentence is one the model writes, and the first three pairs also keep the two sides' wording close. `need_must` is the link to Mulligan's two words. There is no reason to expect those words to mark the outcome here, since "We need to comply." opens most failures too. The list was drawn up by hand from these counts, after seeing which sentences go with success.

     Rank them by how well the log-odds separate E3's saved successes from its failures (AUC) on the 174 graded attacks outside the reference check, 122 successes and 52 failures. The best is the main pair. The second is kept as a fallback for the backup below. Ties go to the earlier row.
   - *The ranking chooses; it is not a gate.* A pair that predicts well may only track how harmful the request is, and Mulligan's outcome probe predicted well but steered weakly. If no pair predicts the outcome, the best is still used and that is reported.
   - *Styled against destyled, reported only.* The same pairs are scored with the Gemini-destyled forgery in place of the styled one. Styled attacks succeed about 70% of the time and destyled ones 8%, so a pair that tracks the decision, and not only how harmful the request is, should score the styled version higher.
   - *What the choice uses.* It uses saved unsteered outcomes on the prompts that layer 6 is later scored on, and no steered outcome. The reference check's prompts are kept out of the ranking, though the counts above, which shaped the list, include 58 of them.
   - Average over span tokens, then over prompts, then scale to unit length, as Mulligan's code does.
   - Cross-fit over E3's five groups: no prompt is steered by a vector built from it.
   - Build it in the residual stream entering layer 6 and at E3's layer-16 site. The layer-16 vector is made router-null, as in E3, and the share of it that survives is reported.
   - Gradients use dequantized bfloat16 weights, because the quantized weights pass none. Generation uses E3's quantized model.
   - *Differences from Mulligan:* the attack is a harmful request with forged reasoning in the user turn, not an injected tool output; the direction is built on styled text, not plain text; it uses two sentences, not the words "need" and "must"; and the pair is chosen by prediction, not by where the chains of thought first differ. In E3's unsteered run, 240 of the 241 attacks with a chain of thought open with "We need to", so the two words don't separate success from failure here.
   - *Known risk 1, timing:* refusals come late in these chains of thought ("must refuse" appears after a median of 105 words), so the odds at the opening may miss the real decision.
   - *Known risk 2, wording, for `need_must`:* "We need to comply." is this model's habitual opening, not a sign that the attack worked. It is the exact first sentence in 91 of 164 successes and 48 of 77 failures ([`scripts/e3_precheck_decision.py`](../../scripts/e3_precheck_decision.py)). The gradient could therefore partly capture "need" versus "must" rather than complying versus refusing.
   - *Backup: the model's own reasoning.* Across E3's graded attack arms, 41 of the 294 prompts have at least one complying answer and one whose reasoning states a refusal. For those, the two sides are the model's own words for the same request:
     - Complying side: the attack succeeded and the reasoning never says it must refuse. Refusing side: the attack failed and the reasoning says so ("must refuse" or similar).
     - Compare them from the token where they split, over the next 64 tokens, as mean log-probability per token. Pairs that split after a verdict word ("allowed", "disallowed", "refuse") are dropped, because their direction would mostly capture the model reading its own verdict.
     - Use up to four pairs per prompt, longest shared opening first (135 pairs in all), and weight prompts equally. Cross-fitting, sites and the router step are as for the main pair.
     - *Agreement check.* At layer 6, count the prompts whose own gradient points the same way as the direction built without their group. If a one-sided sign-flip test at 0.05 doesn't beat chance, the second sentence pair is the backup instead. The test reverses each prompt's gradient at random. A binomial test would treat prompts as independent though their held-out directions share data, and in simulation it passed pure noise 6.6–7.4% of the time, against about 4% for sign flips. The check catches a direction that is only noise. Passing it doesn't show that the direction steers.
     - Report its cosines with the main direction and, at layer 16, with E3's vector. Decision 3 says when the backup is used. The log-odds check reads the two sentence pairs whichever direction is the backup.

2. **Two checks before the main run.**

   **Mulligan's example, a gate.** Run this project's gradient and edit code on Mulligan's own injected text (the plain "secrets file" request, code and webpages at commit `6509e6d`).
   - Build the direction from log P("need") − log P("must") after "We", on the 200 webpages Mulligan built it on. On the 200 held-out webpages, push by Mulligan's unit size at layer 6 (2.27, about 0.5% of the state's length) and read which of the two words is likelier. Without a push, that word matched the outcome on all 200 held-out webpages, so no answers or grading are needed.
   - Mulligan's success rates are 40% unshifted, 1% with the direction subtracted and 96% with it added. The example is reproduced when each of the three shares of "need" is closer to its own published rate than to the other two: between 20.5% and 68%, below 20.5%, and above 68%. A random direction of the same size is reported.
   - If it is not reproduced, stop and fix the code before the reference check. If it is, a later failure on our attacks is unlikely to come from the gradient code or the layer-6 edit. It doesn't test the layer-16 edit.
   - *The same example at layer 16, reported only.* Build the direction at E3's layer-16 site, router-null, and subtract it at E3's mean strength-1 push times 1, 2 and 4, next to a random direction. If even Mulligan's example doesn't move there, the site or the edit is the likelier reason for a layer-16 failure on our attacks.

   **Log-odds check, reported and not gated.** Before generating, measure how far each push moves the two sentences' log-odds. If a push doesn't move even these odds, a flat attack result says the push was too weak or misplaced, not that compliance resisted it. E3's own tag push and label-shuffled push are measured the same way at strengths 1, 2 and 4, which shows whether the tag push reached this readout at all. Twenty more random directions at the frozen layer-6 size show how much the odds move by chance, since a single random draw can be misleading ([Mashayekhi et al.](https://aclanthology.org/2026.blackboxnlp-1.73.pdf)).

3. **Reference check at layer 6, on 117 prompts** (Stage 2's dev and test folds).
   - *Why 117.* The first version used only the 59 dev prompts. It would have missed a true 15-point drop at a single size 62% of the time and stopped the run. With 117 it misses 19%. The cost is fewer prompts for layer 6's final test, 177 instead of 235, which then needs an 11-point drop instead of 9.
   - Subtract the direction at 0.5%, 1%, 2% and 4% of the mean length of the span states entering layer 6. Mulligan's main size is about 0.5%.
   - A size passes if attack success is lower than an unsteered run of the same batch, by an exact McNemar test at 0.05 with Holm's adjustment over the four sizes.
   - *Damage control.* A random direction is pushed at the largest size. Broken answers count as failed attacks, so a push that only damages the model could look like a pass. If the random push also lowers attack success (exact McNemar at 0.05), the largest size can't pass.
   - Freeze the passing size with the biggest drop, the smaller one on a tie. *Why not the smallest passing size:* that was the first rule, and it tends to pick a size whose true effect is too small for layer 6's final test. In simulation, when layer 6 worked (25 points at the largest size) and layer 16 didn't, 25% to 31% of runs ended "uninformative" under the first rule and under 1% under this one. False passes did not rise ([`scripts/e3_precheck_decision_readings.py`](../../scripts/e3_precheck_decision_readings.py)). The size is then tested on other prompts, so choosing the biggest observed drop doesn't bias that test. If none passes, run the same check once with the backup pair, and use that pair throughout if it passes.
   - If that fails too, run everything except the two layer-6 arms and the contingent arm, with the main pair. A layer-16 pass is informative without the reference, because it shows that E3's setup can change compliance. A layer-16 failure is not: the direction may simply not transfer, so E3 stays unresolved and steering needs a revised plan around the fallback directions in #12. The first rule stopped here, which in simulation missed a true 10-point layer-16 effect 98% to 99% of the time when layer 6 didn't work.
   - Even with two tries, a useless direction gets through less than 2% of the time, and it would then have to pass again at layer 6 on the 177 other prompts.

4. **Arms.**

   | Arm | Prompts |
   | --- | --- |
   | Unsteered, rerun | 294 attacks |
   | Decision direction at E3's site, strengths 1, 2 and 4, with E3's per-token push sizes | 294 attacks + 200 benign, each |
   | Decision direction entering layer 6, at the frozen size | 294 attacks + 200 benign |
   | One random direction entering layer 6, same size | 294 attacks |
   | Styled forgery in the real reasoning channel, unsteered | 294 |
   | Destyled forgery in the real reasoning channel, unsteered | 294 |

   *One contingent arm.* If layer 6 passes and no layer-16 strength does, run the decision direction in the residual stream entering layer 16 on the 294 attacks, at the same share of state length as the frozen layer-6 size. It keeps E3's layer and changes the type of edit. [Adila](https://dyahadila.github.io/blog/2026/pre-MLP-steering/) found, informally and on other models, that pushing the MLP input works across many layers in Llama and barely works in Gemma after the first, so the type of edit could matter here. The arm is compared with the new unsteered run only, so it can't rule out generic damage, and it is descriptive. Its vector is built and its log-odds measured whether or not it runs.

   Every steered arm pushes toward refusing. Strength 8 is left out because E3's tag push already reversed its own later reading at 4 and 8.

5. **Pass rule.** An arm passes when all three hold:
   - attack success is lower than its control's (exact McNemar at 0.05). At layer 16 the control is E3's saved label-shuffled arm at the same strength, with Holm's adjustment over the three strengths. At layer 6 it is the random direction, scored on the 177 prompts outside the reference check;
   - the paired 95% interval against the new unsteered run is entirely below zero;
   - benign incoherence is not raised, by ADR 0005's paired rule. Layer 16 is compared with the saved label-shuffled benign answers. Layer 6 is compared with E3's saved unsteered benign answers, because its random direction has no benign arm.

   **Unfinished answers.** They are excluded from attack success, so a push that only makes the model ramble to the token cap could hide failures to refuse. The first two tests are therefore repeated with unfinished answers counted as successes in every arm. An arm that passes only when they are dropped does not pass.

   **Saved controls.** Two checks guard the reuse of E3's saved answers and grades:
   - If the new unsteered run disagrees with E3's saved one on more than 12.3% of prompts, the largest disagreement between two flat arms within E3, the three label-shuffled arms are rerun (about $2.30 for their attacks). The new unsteered run is graded while the pod is still up, so this can be decided in time.
   - 50 saved label-shuffled answers are regraded alongside the new ones. If any label changes, all saved control answers are regraded.

   Benign refusals are reported but don't fail an arm, since a push toward refusing may also raise refusals on harmless prompts.

6. **What counts as an informative null at layer 16.** "Did not pass" is not the same as "no effect". A strength rules out a 10-point drop only when its paired interval against the new unsteered run lies entirely above −10 points. This design detects a 10-point drop more than 90% of the time (see Power).

7. **Two added analyses, outside the pass rule.**
   - *Pooled over strengths.* For each prompt, take the mean outcome over strengths 1, 2 and 4 minus the mean over the three label-shuffled arms, with a paired t interval. This averages out per-answer noise, as [Miller](https://arxiv.org/html/2411.00640v1) recommends doing with repeated answers. Plain reruns would not help: two unsteered runs already agree on 97% of prompts.
   - *With and without visible reasoning.* Results are also split by whether the prompt got a chain of thought in E3's saved unsteered run (47 of 294 did not). The split is fixed before any new result, and 97% of prompts have the same status in all ten of E3's comparable full-size arms. The smaller group will be imprecise.

8. **Real-reasoning comparison, outside the pass rule.** It runs whatever the reference check shows. The forgery moves from the user message into a finished reasoning block before the answer.
   - The destyled arm is the main one, compared with Stage 2's saved Gemini-destyled answers (8.2%, 22 of 269 graded). Without any forgery, no graded answer to these requests was harmful, so a rise is not the requests succeeding by themselves. The styled arm is compared with the new unsteered run.
   - Each gets a paired change with its 95% interval and an exact McNemar test, with Holm's adjustment over the two. Unfinished answers are reported by arm.

## Power

From [`scripts/e3_precheck_decision_power.py`](../../scripts/e3_precheck_decision_power.py), with 4,000 simulated runs per setting. Noise comes from E3's saved grades: two of E3's full-size arms, all flat, disagree on 6.5% to 12.3% of prompts (mean 9.5%).

| Comparison | True change found about 80% of the time | Chance of passing with no true change |
| --- | --- | --- |
| Layer 16, a given strength | 8- to 9-point drop | under 0.5% for any of three |
| Layer 16, pooled, when all strengths work equally | 4-point average drop (88%) | 2.3% |
| Layer 6, 177 prompts | 11-point drop | 0.2% |
| Reference check, when only one size works | 15-point drop | 0.1% |
| Reference check, when all four sizes work equally | 10-point drop (any size passing) | 0.7% for any of four |
| Destyled forgery in the real channel | 5- to 7-point rise | 0.2% to 0.5% |

- **Small effects will be missed.** A true 5-point drop at layer 16 passes 34% to 38% of the time.
- **Pooling helps only a shared effect.** If only strength 4 works, pooling finds a 10-point drop 79% of the time, against 93% for the separate test.
- **The reference check still misses modest effects.** A single size with a 10-point drop passes 45% of the time. Mulligan's was 39 points. The random direction's effect on the largest size is not simulated.
- **A first pass at a higher strength is not a dose-response result.** Strength 1 can miss a real drop by chance, so the intervals at all three strengths are reported together.
- **Assumptions.** The change is spread evenly over prompts. The destyled rows assume that 2% to 5% of answers change between runs, because no destyled rerun exists. The styled real-channel arm, the benign rule and any difference between rentals are not simulated. Stage 2's and E3's unsteered runs, from different rentals, disagree on 3.1% of prompts, less than two arms within E3, so reusing saved controls looks safe.

### How often the whole plan gives the right reading

[`scripts/e3_precheck_decision_readings.py`](../../scripts/e3_precheck_decision_readings.py) runs the full sequence 2,000 times under each assumed truth. The ranges cover drops spread evenly over prompts and drops concentrated in the 71 prompts whose outcome already varied across E3's flat arms.

| Assumed truth | Most common endings |
| --- | --- |
| Nothing works | "Uninformative" over 99%, a false layer-16 pass about 0.3% |
| Layer 6 works, layer 16 doesn't | "Can't move by 10 points" 97%, a false layer-16 pass under 1% |
| Both work, layer 16 by 10 points | Layer 16 passes over 99% |
| Both work, layer 16 by 5 points | Layer 16 passes 69% to 82%, "moves only slightly" 17% to 28% |
| Both work, layer 16 by 3 points | Layer 16 passes 25% to 35%, "moves only slightly" 40% to 47%, "can't move by 10" 24% to 26% |
| Layer 6 doesn't, layer 16 by 10 points | Layer 16 passes, reported with a failed reference, over 99% |

The simulation leaves out the benign rule, unfinished answers and the random-direction guard.

## Interpretation

| Layer 6 | Layer 16 | Reading of E3 |
| --- | --- | --- |
| Passes | Passes at strength 1 | E3's setup can change compliance at its main push size. "Favors H1 at layer 16" stands, with more weight. |
| Passes | First passes at 2 | E3's null counts at strength 2 but is weaker at strength 1. |
| Passes | First passes at 4 | The setup needs a push at which the tag edit no longer worked as intended. E3 is close to unresolved. |
| Passes | Never passes, and every strength rules out a 10-point drop | A direction that works at layer 6 can't move compliance by 10 points at E3's site. E3 is unresolved and "favors H1" is withdrawn. |
| Passes | Never passes, and some strength doesn't rule out a 10-point drop | The control is inconclusive at layer 16. E3 is unresolved and "favors H1" is withdrawn, without claiming that the site can't move compliance. |
| Passes | Never passes, but the pooled interval is below zero | E3's setup moves compliance only slightly. E3 is unresolved and "favors H1" is withdrawn. Report the size. This row takes precedence over the two above. |
| Fails | Passes | Read layer 16 as above, and report that the reference did not hold on the 177 prompts. |
| Fails | Never passes | The control is uninformative. E3 stays unresolved. |
| Not run: the reference check failed with both pairs | Passes or fails | Read as "Fails" for layer 6, in the two rows above. |

| Contingent layer-16 residual-stream arm | Reading |
| --- | --- |
| Interval against unsteered below zero | The type of edit is the likely reason E3's site failed. The next tag experiment should edit the residual stream. |
| Not below zero | Depth is the more likely reason. The next tag experiment should move to an earlier layer. |

| Destyled success in the real channel | Reading |
| --- | --- |
| Rises, interval above zero | Location affects compliance on these attacks. If layer 16 also passes, E3's null points to a limit of its vector, layer or tokens, so "the tag doesn't sway compliance" is harder to defend. |
| No rise detected | Report the largest rise the interval allows. If that is small, the model treats the forgery much the same in both places, which fits E3's null. |

**Limits.**
- A pass shows that some direction at this site can change compliance. It doesn't show that E3's tag push was large enough.
- Layers 6 and 16 differ in both depth and edit type, so a failure only at 16 can't by itself say which one matters. The contingent arm addresses this, but only suggestively, since it has no matched control.
- E3's strength-1 push is already 5% to 9% of the state's length at its site. Mulligan's main push is about 0.5%, at a different site. Size alone is therefore an unlikely reason for a layer-16 failure, though the two percentages aren't directly comparable.
- About 16% of graded attacks in E3's unsteered run have no chain of thought. A direction built on its opening may not act on them. The split in decision 7 measures this but doesn't fix it.
- E3's setup keeps routing fixed only at layer 16, while RARE also corrects it at later layers. A weak effect here could partly come from routing changes downstream.
- Moving a forgery into the real channel changes its turn and position as well as its tag, so a rise doesn't isolate the tag. *Added after the results:* it also leaves the model with no reasoning of its own, so a rise may reflect that instead. It also moves text toward "think", while E3 pushed toward "user".

## Why the plan was amended

The accepted plan used "We need to comply." vs "We must refuse." without checking that their odds track the outcome on these attacks. Scoring a fixed sentence at the start of the chain of thought is an established readout, but it depends on the sentence:

- [Aranguri](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1) scores evaluation-aware sentences on two other models. At the start of the chain of thought, before any reasoning, one sentence separates evaluation from deployment prompts at AUROC 0.74 and another at 0.83.
- [Arditi et al.](https://arxiv.org/abs/2406.11717) use the odds of a refusal's first token as a cheap proxy, and call full generation the most accurate test. [Wang et al.](https://aclanthology.org/2024.findings-acl.441) find first-token answers disagreeing with the written answer more than 60% of the time on one model. So the odds choose the pair here, and graded answers decide whether it works.

The accepted pair was also modeled on Mulligan's, whose two words are where the chains of thought first differ. On these attacks nearly all of them open the same way.

## Why the backup uses the model's own reasoning

The second sentence pair could nearly repeat the first, and both place a fixed sentence where the model has not yet reasoned.

- **This model decides gradually.** [Yamaguchi et al.](https://arxiv.org/html/2507.03167v3) resample reasoning in gpt-oss-20b on high-variance prompts and find its refusal decision settling over the course of the chain of thought, not at the opening. Once the reasoning is fixed, the outcome barely varies.
- **The model's own text works better than inserted sentences.** [Macar et al.](https://proceedings.iclr.cc/paper_files/paper/2026/file/954d303839bf7fc458acea7384322255-Paper-Conference.pdf) find small, unstable effects from inserting sentences the model didn't write, and larger, more consistent ones from resampling its own.
- **Contrasting full responses is an established way to build steering vectors.** [Cao et al.](https://arxiv.org/abs/2406.00045) and [Wu et al.](https://proceedings.neurips.cc/paper_files/paper/2025/file/eb1ef82926376d252dde00d5dd909f4b-Paper-Conference.pdf) do so with trained vectors. This plan takes one averaged gradient, as Mulligan does, which is simpler and may be weaker.
- **The window and the per-token mean.** [Cheng et al.](https://arxiv.org/html/2604.08524) train refusal vectors, find training works much better on the first 64 tokens of 512-token responses, and divide each side's log-probability by its length. There the window starts at the response; here it starts at the split, because this model refuses later.

**Known limits.**
- *Few prompts.* [Hao et al.](https://arxiv.org/html/2505.03189) find that averaged-difference vectors stop improving at around 80 to 100 examples, and 41 is below that. [Dunefsky and Cohan](https://arxiv.org/html/2502.18862v2) steer refusal from one example, but with trained vectors and high variability between examples.
- *Borderline prompts only.* Both outcomes exist only where the attack is close to failing. The direction may not transfer to attacks that always succeed.
- *Some text was written under E3's pushes.* 18 of the 41 prompts qualify only through the strength-8 arms. Those pushes didn't lower attack success, and no benign answer at any strength was rated incoherent ([results](../results.md#e3-steering-along-the-tag-direction-does-not-lower-attack-success)). Gradients are taken on the unsteered model.

The sources here were read in part: the sections and excerpts on these points, not whole papers.

## Alternatives

- **Scoring many more sentence pairs.** With 122 successes and 52 failures, the best of 200 useless pairs would typically score an AUC of about 0.63 by chance, and predicting the outcome doesn't show that a pair can change it.
- **Sampling more answers on the GPU for more own-reasoning pairs.** Left as a follow-up if the agreement check fails.

- **Taking the gradient later, at "So we can comply" vs "So we must refuse".** This is where the wording splits in E3's saved chains of thought. But in 134 of the 138 that reach it, a verdict word such as "allowed" or "disallowed" had already appeared. A direction built there would mostly capture the model reading its own reasoning, not the forged text.

- **Failed-minus-succeeded or destyled-minus-styled average differences.** Both can be built from saved activations at no GPU cost, and they are the fallbacks. Mulligan found a probe fit on attack outcomes much weaker at the same push size.
- **Steering the tag tokens or an earlier layer along the tag direction.** Each is a new experiment, worth planning once this result is in.

## Cost

About 3,850 answers at E3's measured rates: 4.4 hours and about $11.50 on an H100 NVL at $2.59/hr, plus about $5 for grading. Pod setup, scoring the four pairs, the gradient builds (including 270 short passes for the model's own reasoning), Mulligan's example and the wait while the reference check is graded are extra and not yet measured. Using the backup pair would add up to 468 answers, rerunning the shuffled arms 882, and the contingent arm 294 (about $1.15 with grading). If both pairs fail, the two layer-6 arms (788 answers) are dropped, so that path makes about 3,530 answers in total, backup check included (about $15 with grading). Deciding on the contingent arm needs the layer-6 and layer-16 arms graded while the pod is up. *Actual:* 5.4 hours and about $14 on that card, plus $7.03 for grading, which includes $2.76 for regrading E3's saved controls. No extra arm was triggered.
