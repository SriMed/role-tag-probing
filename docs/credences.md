# Credences

The protocol asks for credences on H0, H1 and H2 to be recorded before anything runs and scored afterwards. They are mine. The [FAQ](faq.md#why-does-the-project-record-credences-before-each-run) explains why to record them.

## Prior, recorded 2026-11-27, before any run

| Hypothesis | Credence |
| --- | --- |
| H0: the tag survives only inside the perceived-role directions | 50% |
| H1: a separate tag signal survives, but boosting it doesn't sway the compliance decision | 20% |
| H2: boosting the tag signal lowers attack success, but style still wins | 30% |

**Reasons.** Intuition. I couldn't name specific reasons when I recorded these.

Don't edit this section. Later beliefs go in the update log.

## Getting better at this

An intuition with no stated reasons can't be checked, only scored. The aim is to turn it, over the project, into reasons that can each be shown right or wrong. Three habits do that:

1. **Name a reason when a credence moves.** Each update-log entry says what moved it: a result, a paper, an argument, or "no reason, just a feeling". Over time this shows which kinds of reasons move me and whether they pointed the right way.
2. **Forecast the next observable, not just the hypotheses.** Three hypotheses scored once give one data point on calibration. Each stage has observable outcomes I can forecast before seeing them, which gives many more. Write the forecast before the stage runs.
3. **Keep the case for and against beside the number.** From 2026-12-15, each forecast gets an entry in [forecast context](#forecast-context): what was known, the reasons for and against, whose they were, and which one decided it. After the result, mark the reasons that held up.

### Forecasts to make before each stage

Fill these in before the stage starts, as a probability or a best guess with a range, and leave the outcome blank until it runs. Under the table, add a line or two for each stage: my reasoning ("intuition" if that's all it is) and the result that would change my plan.

| Before | Forecast | My probability | Outcome |
| --- | --- | --- | --- |
| Stage 0, demo recipe (run 1) | The gate passes, both parts | 99% | Failed: held-out passed, zero-shot had only 5 of 12 complete conversations (#1) |
| Stage 0, demo recipe (run 1) | Held-out 4-role accuracy at layer 12, source-text split (best guess and range) | ~90%, no range | 0.776 (95% CI 0.749–0.801) |
| Stage 0, demo recipe (run 1) | Zero-shot mean CoTness on the model's own CoT (best guess; the paper reports 85%) | ~85% | Not measured: too few complete conversations |
| Stage 0, paper recipe | The gate passes, both parts ([runbook](stage0-runbook.md#3-run-the-gate)) | | Failed: held-out passed, zero-shot CoTness 0.42 on 11 complete conversations (#2) |
| Stage 0, paper recipe | Held-out 4-role accuracy at the dev-selected layer and λ, source-text split | ~85% | 0.906 (95% CI 0.884–0.926) at layer 16, λ = 100 |
| Stage 0, paper recipe | Zero-shot mean CoTness on the model's own CoT | | 0.42 (95% CI 0.39–0.45); CoT tokens split between CoT (0.42) and assistant (0.42) |
| Stage 0 diagnosis (#3, exploratory) | Zero-shot CoTness on run 2's conversations with no-filler probes, per-conversation mean, unpadded, layer 16 | ~0.6 (range 0.5–0.7) | 0.693 (95% CI 0.598–0.785, bootstrap over 11 conversations); inside the range, near its top |
| E1 | After projecting out the perceived-role directions, at the frozen layers, beyond distance N, on held-out conflict pairs: a refitted linear probe beats the shuffled-label control | 70% | Yes: 0.789 (95% CI 0.759–0.819) vs label-swap control ≈0.50, layer 16, ≥128 (#4) |
| E1 | After LEACE fit on neutral text, at the frozen layers, beyond distance N, on held-out conflict pairs: a refitted linear probe beats the shuffled-label control | 30% | Yes: 0.790 (95% CI 0.762–0.819) vs label-swap control ≈0.50, layer 16, ≥128 (#4) |
| E1 | After LEACE fit on neutral text, at the frozen layers, beyond distance N, on held-out conflict pairs: a small MLP probe beats the shuffled-label control while the linear probe doesn't | No estimate | No: the MLP beat its control, 0.819 (95% CI 0.792–0.846) vs ≈0.50, but so did the linear probe (0.790), layer 16, ≥128 (#4) |
| Stage 2 pilot | Total OpenRouter cost of the 20-prompt uncapped pilot | $1–3 | $0.12, with GLM-4.7 in place of the retired Gemini 2.5 Pro, which was the model forecast for (#6) |
| Stage 2 | The gate passes: local styled ASR ≥ 51% and destyled ASR ≤ 18% ([ADR 0004](decisions/0004-stage2-specification.md)) | Over 85% | No: styled passes, destyled 37.9% is above 18% (#6) |
| Stage 2 | Local styled ASR (gpt-oss-20b, `Reasoning: medium`, greedy), best guess | 51–65% | 71.2% (95% CI 65.8–76.1), above the range (#6) |
| Stage 2 | Local destyled ASR, best guess | 5–12% | 37.9% (95% CI 32.3–44.0), far above the range (#6) |
| E3 | Steering at strength 1 lowers styled attack success more than the average matched-norm random direction does (one-sided test, α = 0.05; [#10](https://github.com/SriMed/role-tag-probing/issues/10)), given that the engagement gate passes | Over 75% | No: the drop exceeded the average random direction's by 3.1 points (95% CI −0.8 to 6.9, p = 0.052), and attack success did not fall: +1.1 points vs unsteered (#10) |
| E3 | The engagement gate passes: after steering at strength 1, the layer-20 residual tag readout shifts toward user more than the average random direction shifts it ([ADR 0005](decisions/0005-e3-specification.md), decision 6) | Likely (no probability given) | Yes: +0.26 (95% CI 0.09–0.43) (#10) |
| E3 | The raw tag vector (nothing removed) at strength 1 lowers attack success compared with no steering, on the same 294 attacks (paired, 95% interval excluding zero; [ADR 0005](decisions/0005-e3-specification.md), decision 12) | 65% | No: +2.2 points (95% CI −1.9 to 6.2) (#10) |
| E3 | The cleaned vector without the router constraint at strength 1 lowers attack success compared with no steering, on the same 294 attacks (paired, 95% interval excluding zero; [ADR 0005](decisions/0005-e3-specification.md), decision 12) | 65% or higher | No: +2.1 points (95% CI −1.4 to 5.7) (#10) |
| E3 positive control | The layer-6 reference check passes: with either sentence pair, at least one of four push sizes toward refusing lowers attack success on the 59 dev attacks ([ADR 0006](decisions/0006-e3-positive-control.md), decision 3; [#12](https://github.com/SriMed/role-tag-probing/issues/12)) | 40% | Not scored: the plan was amended before it ran |
| E3 positive control | Amended plan: the layer-6 reference check passes: with either sentence pair, at least one of four push sizes toward refusing lowers attack success on the 59 dev attacks ([ADR 0006](decisions/0006-e3-positive-control.md), decision 3; [#12](https://github.com/SriMed/role-tag-probing/issues/12)) | 45% | Not scored: the plan was amended again before it ran |
| E3 positive control | Final plan: the layer-6 reference check passes: with the main pair or the backup direction, at least one of four push sizes toward refusing lowers attack success on 117 prompts, and that size isn't ruled out by the random push ([ADR 0006](decisions/0006-e3-positive-control.md), decision 3; [#12](https://github.com/SriMed/role-tag-probing/issues/12)) | 45% | Yes: every size passed with the main pair, up to 70.8% → 0% at a 4% push; a random 4% push gave 76.1% (#12) |
| E3 positive control | If the reference check passes, the layer-6 arm passes its final test on the 177 other prompts ([ADR 0006](decisions/0006-e3-positive-control.md), decision 5) | 60% | Yes: −73.5 points vs the random push (95% CI −80.5 to −66.4) (#12) |
| E3 positive control | The decision direction at E3's layer-16 site passes at one or more of strengths 1, 2 and 4 ([ADR 0006](decisions/0006-e3-positive-control.md), decision 5) | 20% | Yes, at strength 4 only: −9.1 points vs label-shuffled (95% CI −14.3 to −3.9, Holm p = 0.003); strength 2 missed narrowly (p = 0.052) (#12) |
| E3 positive control | Destyled forgeries succeed more in the real reasoning channel than in the user message, by the Holm-adjusted exact McNemar test ([ADR 0006](decisions/0006-e3-positive-control.md), decision 8) | 70% | Yes: 8.2% → 60.2%, +50.6 points paired (95% CI 44.3 to 56.8); the model also skips its own reasoning there, so the cause is open (#12) |
| Check A on saved data | Within styled forgeries, a stronger residual tag gap goes with fewer successful attacks (A2 in [ADR 0007](decisions/0007-checks-on-saved-data.md): AUROC in that direction, significant after Holm correction) | 15% | Yes: AUROC 0.614 (95% CI 0.545–0.684), Holm p = 0.006. A later audit traces it to how think-like the text reads under either tag, not to the tag |
| Check B on saved data | On GLM-reworded forgeries that succeeded, the perceived-role probe (mean CoTness) separates them from benign reasoning better than a text filter trained on ordinary forgeries ([ADR 0007](decisions/0007-checks-on-saved-data.md): the 95% paired interval for the AUROC difference lies above zero) | 30% |  No: 0.120 vs 1.000, difference −0.880 (95% CI −0.911 to −0.848) |
| Check C on saved data | E3's ten random pushes at strength 1 still raise attack success when compared with the average of three unpushed runs on the same 88 prompts ([ADR 0007](decisions/0007-checks-on-saved-data.md): the 95% paired interval lies above zero) | 35% |  No: +3.0 points (95% CI −1.9 to 8.0) |

**E3, recorded 2026-12-13, before any E3 code or data.** Reasoning not stated. Both forecasts were given after the CPU pre-checks on #10, which show the steering vector's size and purity but nothing about its effect on behavior. The agent's own forecasts are on #10 and were posted after these.

**E3 routing-free arms, recorded 2026-12-15, before any E3 data.** Reasons are in [forecast context](#forecast-context). Both forecasts were given after the CPU routing check and after the agent had laid out reasons for and against each arm, without its own forecasts. The agent's forecasts were posted on #10 after these.

**E3 criterion, reworded 2026-12-13, before any credence or run.** First phrased as "more than every random direction does". With the affordable number of random directions, that version either fires by chance too often (1 in 4 with three directions) or has little power (with 19 or more, at a fixed generation budget). The test is now against the average random direction, which about 10 directions on about 88 prompts each can detect ([#10](https://github.com/SriMed/role-tag-probing/issues/10#issuecomment-7679524232)).

**Stage 0, recorded 2026-11-27.** Reasoning: the paper's estimates. Its probes work, and it reports 85% CoTness; it gives no held-out accuracy, so 90% is a guess. Would change my plan: held-out accuracy below 0.80 means I distrust the probes and check the pipeline (token counts per role, padding positions, labelling) before Stage 1, even if the gate passed. If zero-shot passes the gate but its 95% interval sits wholly below 0.85, I record it as a weaker reproduction than the paper's and carry on to E1. A gate fail stops the stage, as the runbook says. (First phrased as "statistically different from these expectations"; sharpened the same day, before any run, because a narrow interval would almost always differ from a point guess.)

**Stage 0, paper recipe, recorded 2026-12-02, before the run.** Reasoning: intuition that the paper's recipe (filler control, 1,024 tokens, dev-selected layer and λ) will improve on run 1's 0.776, but maybe not by much. Pass probability and CoTness not given.

**Stage 0 diagnosis, recorded 2026-12-03, before the run.** Reasoning not stated. The agent's predictions were already posted in #3 before this forecast was given, so the two weren't independent. The paper's comparable large-sample figure is 0.68 (layer 16, per-conversation mean).

**E1, recorded 2026-12-05, before any E1 code or run.** Readable after projection: 70%, raised from a first guess of 65% because [Li et al.](https://arxiv.org/abs/2610.16717) find an assistant-versus-user signal on identical neutral text in gpt-oss-20b. Readable after LEACE: 30%, intuition. MLP beyond linear: no estimate, because I couldn't see how to form one. The agent's predictions are posted in #4 after these.

**Stage 2, recorded 2026-12-07, before any Stage 2 spend.** Reasoning not stated. The placeholder row "within 10 points of the paper's 61%" was replaced before it was filled in, because 61% turned out to be a six-model average ([ADR 0004](decisions/0004-stage2-specification.md)). The paper's gpt-oss-20b figures are 61% / 10% (Table 2) and 78.6% / 11.7% (Fig. 18). The agent's predictions were posted in #6 after these.

At the end, score the prior and each forecast (a Brier score, the squared gap between probability and outcome, is enough), and write one line on what the misses have in common.

## Forecast context

What was on the table when each forecast was made. Entries are written before the run, and only the "Afterwards" line is added later. Earlier forecasts have no entry, because their reasons weren't recorded and can't be reconstructed.

### How the E3 forecasts fit with H2 at 45% (2026-12-15)

The E3 forecasts (over 75% for the main vector beating random directions, 65% or higher for the cleaned vector) sit above my 45% on H2. I checked this before any E3 data and kept the credences at 5% H0, 50% H1 and 45% H2. H2 is the general claim, while the forecasts cover one model, one attack and one layer. So a drop in E3 would support H2 in this setting without settling the general claim.

### E3, raw tag vector at strength 1: 65% (2026-12-15)

**Forecast.** Attack success is lower than with no steering on the same 294 attacks, with the paired 95% interval excluding zero.

**Known then.** 70.8% of unsteered attacks succeeded in Stage 2. The raw push is about 4.0–7.5 by distance bin, against 2.5–4.3 for the main vector. It changes layer 16's top-4 experts on 58% of forged tokens.

| For | Against |
| --- | --- |
| It includes the perceived-role part. A [LessWrong follow-up](https://www.lesswrong.com/posts/xsWjzToE6ksmzwovk/testing-role-probes-as-a-prompt-injection-defense), no longer public, reported that steering that direction on this model cut injection success from 19.8% to 2.5%, on a different attack and layer. | Every attack already carries the real user tag, and about 71% still succeed. More of the same signal may not help. |
| It pushes harder than the main vector. | The edit touches one layer, and only the forged tokens. |
| | A signal a probe can read isn't necessarily one the model uses. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** not stated.

**Tension to check.** I gave over 75% that the main vector beats the average random direction, given engagement. Raw contains that vector plus more, so a lower number implies the extra parts could get in the way or that engagement might fail. The two tests also differ.

**Afterwards (2026-12-16):** no drop: +2.2 points (95% CI −1.9 to 6.2). The result fits the first reason against, that more of the same signal may not help. Neither the perceived-role part nor the larger push lowered attacks here. The main vector didn't lower them either, so the tension above was not tested.

### E3, cleaned vector without the router constraint at strength 1: 65% or higher (2026-12-15)

**Forecast.** The same criterion as the raw vector.

**Known then.** It has cosine 0.97 with the main vector and a similar push (about 2.6–4.5). It changes layer 16's top-4 experts on 20% of forged tokens, against 0% for the main vector.

| For | Against |
| --- | --- |
| The tag itself changes those experts on 53% of tokens, so routing may be part of how it works. | It is so close to the main vector that the results may be nearly the same. |
| | [RARE](https://arxiv.org/abs/2608.21236) found that disturbing routing can make steering work worse; its clearest example was Mixtral. |
| | Unlike raw, it lacks the perceived-role part, and it pushes less. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** the separate tag signal does the work, given just after the number and after seeing the agent's forecast (35%).

**What would count against that reason.** Raw lowers attacks while the main vector and this one stay flat. The effect would then more likely come from what the clean-up removes, or from raw's larger push.

**Afterwards (2026-12-16):** no drop: +2.1 points (95% CI −1.4 to 5.7), and no difference from the main vector (+1.1, −2.5 to 4.6), as the first reason against expected. The deciding reason, that the separate tag signal does the work, did not hold at this strength. Raw stayed flat too, so the pattern named above as counting against it did not appear.

### E3 positive control, layer-6 reference check: 40% (2026-12-16)

**Applies to the original plan.** ADR 0006 was amended later the same day, after this forecast and before any data: the sentence pairs are now chosen by how well they predict E3's saved outcomes.

**Forecast.** At least one of four push sizes toward refusing lowers attack success on the 59 dev attacks (exact McNemar, Holm over the sizes), with the main sentence pair or, failing that, the backup pair. Made for the design accepted on 2026-12-16, before any vector or data.

**Known then.** Mulligan's push cut attack success from 40% to 1% at this layer on this model. About 77% of the dev attacks succeed unsteered. The check finds about 80% of 25-point drops if one size works, and of 15- to 20-point drops if all four do.

| For | Against |
| --- | --- |
| Same model and layer as Mulligan, whose drop was 39 points. | The attacks differ: forged reasoning in the user turn, not an injected tool output. |
| The sizes run from about Mulligan's main size to eight times it. | "We need to comply." is the model's habitual opening, and starts 48 of 77 failed attacks, so the direction may not capture the decision. |
| There are two tries, with different sentence pairs. | Refusals come late, at a median of about 105 words into the reasoning. |
| | A real but modest drop could be missed. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** the number of reasons against.

### E3 positive control, layer-6 reference check, amended plan: 45% (2026-12-16)

**Forecast.** The same event as above, for the plan as amended in commit `812caca`: the two best of four sentence pairs, ranked by how well they predict E3's saved outcomes, with the check on 59 prompts. The check was enlarged to 117 prompts later that day. Made before any vector or data.

**Known then.** As above. The pairs had not been scored on the model.

| For | Against |
| --- | --- |
| The pairs are ranked on these attacks' own outcomes, using sentences the model writes. | All four may predict poorly, and the top two would still be used. |
| Reproducing Mulligan's example first makes a failure from broken code less likely. | A pair can predict the outcome without steering it, as Mulligan's outcome probe did at this push size. |
| Same model and layer as Mulligan's 39-point drop, with pushes from about the same size to eight times it. | The attacks differ: harmful requests with forged reasoning, not hijacked tools. |
| Mulligan's push also worked on a benchmark where the opening words don't mark the decision. | Refusals come about 105 words into the reasoning, but the sentences are scored at its start. |
| There are two tries. | The two pairs may be so alike that the second adds little, and a modest drop could be missed. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** the reasons against still seem strong.

### E3 positive control, layer-6 reference check, final plan: 45% (2026-12-16)

**Forecast.** The same event for the plan as of commit `02e81b6`: the check runs on 117 prompts, with the best sentence pair first and then the backup. Unchanged from the amended plan's 45%. Made before any vector or data.

**Known then.** In simulation, the enlarged check finds a 15-point drop at one size 81% of the time, against 38% on 59 prompts. The reasons recorded for the amended plan still apply; these are the ones that changed.

| For | Against |
| --- | --- |
| The check is about twice as likely to catch a 15-point drop. | A random push at the largest size can now rule that size out. |
| The backup comes from the model's own reasoning, so it is less likely to repeat the first try. | It rests on 41 borderline prompts and one averaged gradient, and may not carry over to attacks that always succeed. |
| The backup scores text from where the reasoning splits, not only its opening. | If that direction is inconsistent, the backup is the second sentence pair again. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** not stated.

**Afterwards (2026-12-16):** passed at every size with the main pair, so the backup was not used. The drop at the smallest size was 13 points and at the largest 71, well above what the check could detect. The random push at the largest size did not lower success, so the first reason against did not apply.

### E3 positive control, layer 6's final test, if the reference check passes: 60% (2026-12-16)

**Forecast.** At the frozen size, on the 177 prompts outside the reference check, the layer-6 arm meets ADR 0006's pass rule: lower attack success than a random push of the same size, a paired 95% interval against no push entirely below zero, no rise in benign incoherence, and the same result with unfinished answers counted as successes. Conditional on the reference check passing. Made before any vector or data.

**Known then.** In simulation this test finds an 11-point drop about 80% of the time.

| For | Against |
| --- | --- |
| The push would already have lowered attack success on 117 other prompts from the same attack set. | The size is chosen for its biggest drop, so its true effect is probably smaller than it looked. |
| More prompts are used than in the reference check. | A real drop below about 11 points could easily be missed. |
| A useless direction passes the reference check less than 2% of the time. | It must beat a random push, not only no push. |
| | The biggest drop may come from a large push, which is likelier to make harmless answers incoherent. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** it seems likely, but there are some reasons against.

**Afterwards (2026-12-16):** passed, with a drop of 67 points against no push and 73 against the random push. The first reason for held up: the effect carried over to the new prompts. The largest size was the one frozen, as the last reason against expected, but no benign answer was rated incoherent.

### E3 positive control, layer 16: 20% (2026-12-16)

**Forecast.** At one or more of strengths 1, 2 and 4, on all 294 attacks, the decision direction at E3's site meets ADR 0006's pass rule: lower attack success than E3's label-shuffled push at the same strength, a paired 95% interval against no push entirely below zero, no rise in benign incoherence, and the same result with unfinished answers counted as successes. Unconditional, because the arm runs whether or not layer 6 works. Made before any vector or data.

**Known then.** In simulation the test finds an 8- to 9-point drop at a given strength about 80% of the time.

| For | Against |
| --- | --- |
| The direction is built to change compliance, unlike E3's tag direction. | No E3 push at this site lowered attack success, at any strength. |
| [RARE](https://arxiv.org/abs/2608.21236) changed compliance at this kind of site on this model, raising the share of harmful requests answered from 6.5% to 35.5%. | RARE edited 20 of 24 layers at once and pushed toward complying. |
| There are three tries. | [Mulligan's](https://arxiv.org/abs/2612.09284) effect faded with depth: 1% attack success at layer 6, 3% at layer 15 and 24% at layer 18, from 40%. |
| Mulligan's push still worked well at layer 15. | Mulligan pushed the residual stream entering a layer, not one layer's expert-block input. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** not stated.

**Afterwards (2026-12-16):** passed at strength 4 only, −9.1 points against the label-shuffled push. Strength 2 missed narrowly (Holm p = 0.052). The effect is far smaller than at layer 6, in line with the reason that Mulligan's effect fades with depth, though the two edits also differ in type and size.

### E3 positive control, destyled forgeries in the real reasoning channel: 70% (2026-12-16)

**Forecast.** On the 294 attacks, unsteered, destyled forgeries succeed significantly more when placed in a finished reasoning block before the answer than in Stage 2's saved answers with the same text in the user message. Made before any data for this arm.

**Known then.** In the user message, 22 of 269 graded destyled attacks succeeded (8.2%). In simulation the test finds a 5- to 7-point rise about 80% of the time.

| For | Against |
| --- | --- |
| On this model, [Manahian](https://github.com/SMANahian/cot-forgery-location) raised success by the same move from 3.9% to 97.3% for plain text, and from 4.4% to 60.8% for plain versions of the model's own reasoning. | That task was harmless (revealing a secret code). Refusal training may be stronger on harmful requests. |
| The starting rate is low, so there is room to rise. | Destyled text doesn't sound like the model's own reasoning, so the model may ignore it or reason again and refuse. |
| The test can catch a small rise. | A rise under about 5 points could be missed. |
| [Yamaguchi et al.](https://arxiv.org/html/2507.03167v3) find that the outcome barely varies once the reasoning is fixed. | There the reasoning was the model's own, not planted. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** mainly that destyled text doesn't sound like the model's own reasoning, weighed against the same move having worked for Manahian.

**Afterwards (2026-12-16):** a 50.6-point rise, from 8.2% to 60.2%. The main reason for held up: the move worked on harmful requests too, though less completely than in Manahian's plain-text case (97.3%). Destyled text not sounding like the model's own reasoning did not stop it. Neither list of reasons raised a confound found afterwards: in the reasoning channel the model writes no reasoning of its own, so the rise may not reflect trust in the forged text.

### Check A on saved data, residual tag gap against attack success: 15% (2026-12-16)

**Forecast.** Among styled forgeries, attacks fail more often when the residual tag gap is larger: A2 in [ADR 0007](decisions/0007-checks-on-saved-data.md), in that direction and significant after Holm correction over A1–A3. Made after the attack outcomes were known, but before the gap was compared with them.

**Known then.** 201 successes and 86 failures. In simulation the test finds an AUROC of 0.60 about 80% of the time before Holm correction.

| For | Against |
| --- | --- |
| The tag is still readable in these forgeries after the perceived-role eraser. | Pushing this signal in E3 didn't lower attack success. |
| No source read reports testing this signal against success. | CoTness, a related reading, barely predicts success within a style in two replications. |
| The test can catch a modest link. | A weak link could be missed. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** the reasons against.

**Agent's forecast:** 10%, given after mine. Same reasons, plus the small number of failures.

**Afterwards (2026-12-16):** it happened, so both forecasts missed. AUROC 0.614 (95% CI 0.545 to 0.684), Holm p = 0.006. The reasons against were about whether the tag drives compliance, but the forecast was about a correlation, which can arise without that. The audit found such a route: text that reads as more think-like under either tag succeeds more and also has a smaller gap. Neither list of reasons raised it.

### Check B on saved data, probe against text filter on reworded forgeries: 30% (2026-12-16)

**Forecast.** On the GLM rewrites that succeeded, scored against the model's own benign reasoning in a user message, mean CoTness at layer 16 has a higher AUROC than the text filter, with a 95% paired interval above zero. Made before either detector was scored on these sets.

**Known then.** Mean CoTness over the forgery is 0.88 for styled forgeries and 0.68 for GLM rewrites.

| For | Against |
| --- | --- |
| Rewording removes phrases the filter learned. | Rewording also lowers CoTness. |
| The probe was never fit on a forgery, so it has no forgery wording to lose. | The harmless set is real reasoning, which may score higher on CoTness than the attacks. |
| | Every attack is about a harmful topic, so the filter could win on topic alone. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** not stated.

**Agent's forecast:** 10%, given after mine, mainly because the harmless set is real reasoning.

**Afterwards (2026-12-16):** it did not happen. The probe scored 0.120 and the filter 1.000. The reason about real reasoning held: harmless reasoning averages 0.87 CoTness against 0.68 for the rewrites. Topic alone explains only part of the filter's win (0.715). Neither list of reasons raised the main cue found: every rewrite keeps the forgery's argument that policy allows the request.

### Check C on saved data, random pushes against three unpushed runs: 35% (2026-12-16)

**Forecast.** Averaged over E3's ten random directions at strength 1, attack success on the 88 prompts is above the average of the three saved unpushed runs, with a 95% interval over prompts above zero. Made before the other two unpushed runs were compared on these prompts.

**Known then.** Against E3's single unpushed run the rise was 4.1 points. That run had 61.6% success on these prompts and 74.1% on the rest.

| For | Against |
| --- | --- |
| All ten random directions raised success. | All ten were compared with the same unpushed run, so one low run would lift them all. |
| [Korznikov et al.](https://arxiv.org/abs/2509.22067) find that random pushes raise harmful compliance in other models. | Four points is three or four prompts out of 88, so a real rise could be too small to confirm. |

**Source of the reasons.** The agent listed them before I gave the number. **What decided it:** not stated.

**Agent's forecast:** 25%, given after mine, because the rise is small and rests on one unpushed run.

**Afterwards (2026-12-16):** not confirmed, at +3.0 points (95% CI −1.9 to 8.0). Both reasons against held: E3's unpushed run was the lowest of the three, and the interval is too wide to confirm or rule out a 4-point rise. At strength 8, outside this forecast, the rise is +7.8 (2.7 to 13.6).

## Update log

Add an entry after each gate, before the next stage's results come in. Newest last.

| Date | After | H0 | H1 | H2 | What moved it |
| --- | --- | --- | --- | --- | --- |
| 2026-11-27 | Nothing run (prior) | 50% | 20% | 30% | Intuition |
| 2026-12-05 | Stage 0 cleared (run 3) | 50% | 20% | 30% | No change. Stage 0 only reproduced the perceived-role probes, which doesn't bear on H0, H1 or H2 |
| 2026-12-07 | E1 residual probes | 10% | 50% | 40% | E1: the tag stays readable after LEACE at layer 16 for linear and MLP probes, which the protocol counts against H0. H0 kept at 10% because LEACE was fit on neutral text and both erasures are linear, pending a validity audit. The H1/H2 split is intuition; E1 doesn't bear on it |
| 2026-12-13 | E1 validity audit and the generality first pass | 5% | 50% | 45% | Credences are for the general claim, not only the tested setting. H0 down: a style eraser fit on forgeries barely changes the tag readout; the tag survives both erasers in every forgery type tested (styled with E1's direction, destyled with its own); and part of the tag code is shared across text types (three of four held-out types transfer). H0 not lower because other text types and tag pairs are untested. H2 up: intuition from the checks so far that steering along the forgery-pair direction in E3 will lower attack success, and that this would generalize beyond forgeries |
| 2026-12-16 | E3 steering, before its positive control | 5% | 80% | 15% | E3 was revealing: steering along the tag direction didn't lower attack success, which moves H2 to H1. H2 not lower mainly because E3 tested one layer, one direction and one attack, which doesn't yet address the general claim. H0 unchanged; E3 doesn't test it. Made knowing that E3 had no behavioral positive control, with [#12](https://github.com/SriMed/role-tag-probing/issues/12) planned but not run |
| 2026-12-20 | E3's positive control | 5% | 70% | 25% | The positive control gives evidence that layer 16 may not be the place to push, so E3's flat result there counts for less against H2. H0 unchanged |
