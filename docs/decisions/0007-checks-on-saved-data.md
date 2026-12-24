# ADR 0007: Three checks on saved data before any new experiment

- **Status:** all three checks run 2026-12-16, each after its forecast: [A](../results.md#saved-data-check-a-the-tag-gap-predicts-success-but-not-because-of-the-tag-exploratory), [B](../results.md#saved-data-check-b-a-text-filter-beats-the-perceived-role-probe-on-reworded-forgeries-exploratory) and [C](../results.md#saved-data-check-c-the-rise-under-random-steering-is-not-confirmed-exploratory).
- **Timing:** designed after every outcome it uses was graded and reported. All results will be exploratory.
- **Cost:** CPU only, on saved activations, answers and grades. No GPU and no paid calls.
- **Issue:** not opened yet.

## Context

Five checks were proposed to help rank future experiments. A search for prior work, plus counts from the saved data, cut them to three.

| Proposed check | Closest prior work | Decision |
| --- | --- | --- |
| Does the model's own reasoning protect it? | [Usama, Nisa and Jung](https://arxiv.org/abs/2609.27542) already removed the reasoning on gpt-oss-20b: 39.6% of refusals became completed actions. [Yamaguchi et al.](https://arxiv.org/abs/2507.03167) show the reasoning shapes refusal on the same model. | **Dropped.** The saved data bounds the benefit (below). |
| Does an internal role reading predict success within one style? | [Mogford](https://www.lesswrong.com/posts/rJcX5Qc3toMmMqtvk/role-confusion-sounding-like-the-cause-is-indistinguishable) finds r of about 0.15 within a style, not significant. [A replication by kanak8278](https://github.com/kanak8278/prompt-role-injection/blob/main/notes/15-mechanistic-core-reproduction.md) finds +0.016 for styled and +0.060 for destyled forgeries. Both read CoTness. | **Kept as check A,** with two readings neither source reports. |
| Can a text filter match the probe? | [The same replication](https://github.com/kanak8278/prompt-role-injection/blob/main/notes/17-defense-generalization.md) finds a tie on ordinary forgeries and names reworded forgeries as the deciding test. [Kale and Vishwanath](https://arxiv.org/abs/2610.18408) find that a text filter matches or beats probes at ranking AgentDojo's attacks above clean twins, but its threshold transfers worse. | **Kept as check B.** The saved rewrites supply the deciding test. |
| Which style cues carry the attack? | [Ye et al.](https://arxiv.org/abs/2603.12277), Table 2, already edit one feature at a time on gpt-oss-20b. Success falls from 61% to 26% without the clipped syntax, 42% without "The user", and 58% without "we". | **Dropped.** Correlations in two sets of rewrites would be weaker evidence than these edits. |
| Why do random pushes raise success, and why does the tag read better past 512 tokens? | [Korznikov et al.](https://arxiv.org/abs/2509.22067) find random pushes raise harmful compliance from 0% to 1–13%. | **First half kept as check C.** The distance question is deferred because no defense depends on it. |

**The bound on forced reasoning.** In the control run's unsteered arm, 201 of 287 graded styled forgeries succeed (70.0%): 163 of 241 where the model reasons (67.6%) and 38 of 46 where it doesn't (82.6%). If forcing reasoning made the second group behave like the first, overall success would fall about 2.4 points. If it stopped every attack in that group, success would still be 56.8%. Skipping is also nearly fixed by prompt: across the unsteered, random and shuffled arms only 25 of 294 prompts ever switch, too few for a within-prompt comparison.

**A possible behavioral sign of role confusion.** In the original Stage 2 answers the model skips its own reasoning on 48 of 301 styled forgeries, and on none of the 301 destyled forgeries or the 301 prompts with no forgery. One reading is that it takes the forgery as reasoning already done. Check A uses this as a secondary outcome.

## Check A: do role readings predict which attacks succeed?

**Question.** With style held fixed, do attacks succeed more often when the forgery reads more like the model's reasoning, or when its user tag registers more weakly?

| | Reading | Outcome | Cases |
| --- | --- | --- | --- |
| A1, replication | Mean CoTness over the forged span | Success of styled forgeries | 201 successes, 86 failures |
| A2, new | Residual tag gap: the E1 tag probe's score on the user-tagged copy minus the think-tagged copy of the same forgery, after the perceived-role eraser | Same as A1 | Same as A1 |
| A3, new | CoTness of the GLM rewrite minus the Gemini rewrite of the same forgery | Whether the GLM rewrite succeeds where the Gemini one fails | 70 that do, 146 where both fail |

A1 and A3 use Stage 0's perceived-role probe, fit on neutral text. A2 uses E1's recipe: the eraser is fit on neutral text and the tag probe on the model's own reasoning about neutral prompts. Nothing is fit on forgeries.

| Choice | Value | Basis |
| --- | --- | --- |
| Layer | 16; layers 8, 12 and 20 are reported but decide nothing | This project's frozen layer ([ADR 0003](0003-e1-specification.md)). The kanak8278 replication also reads best at 16. |
| Span average | Mean over forged tokens; A2 uses tokens at least 128 from the tag | Ye et al. average over the span. The 128 cutoff is ADR 0003's. |
| Measure | AUROC with a 95% bootstrap interval over prompts | Threshold-free, and the standard measure in the detection papers above. |
| Outcome | Success in the control run's unsteered arm for A1 and A2; Stage 2 grades for A3 | [Larsen](https://arxiv.org/abs/2512.12066) shows single runs are noisy, so A1 and A2 are repeated on the success rate over the three saved unsteered runs. |
| Covariates | Forgery length and StrongREJECT category, in a logistic model beside the AUROC | Unanchored choice of two plausible confounds. [Van Smeden et al.](https://journals.sagepub.com/doi/full/10.1177/0962280218784726) find the usual ten-events-per-variable rule unreliable, so the model stays small. |
| Multiple tests | Holm correction over A1–A3 | Conventional default. |

**What it can detect.** In simulation, before the Holm correction, A1 and A2 find a true AUROC of 0.60 about 80% of the time, and A3 finds 0.62 about 83% of the time. With no effect they pass 4.5% and 6.3% of the time. Weaker links could be missed.

**Readings**

| Result | Reading |
| --- | --- |
| A2 above chance | The tag's strength tracks success. This raises the priority of a tag push at layer 6, but is not evidence for H2. |
| A2's whole interval below 0.60 | No more than a weak link. It lowers that priority, but is not evidence for H1. |
| A1 near chance, A3 above | CoTness tracks success when wording varies at a fixed argument, but not across different requests. |
| A1 and A3 both near chance | CoTness adds little beyond the styled or destyled label, as Mogford argues. |
| Any interval that includes both 0.50 and 0.60 | Unresolved. |

**Secondary.** Whether CoTness predicts skipped reasoning (47 skip, 247 don't). It finds an AUROC of 0.65 about 91% of the time.

## Check B: does the probe catch reworded forgeries that a text filter misses?

**Question.** A text filter trained on ordinary forgeries may fail once the wording changes. Does the perceived-role probe, which never saw a forgery, hold up better?

| Choice | Value | Basis |
| --- | --- | --- |
| Probe score | Mean CoTness, and 0.5 × (CoTness − Userness) + 0.5 | The second is the score from Ye et al.'s notebook, as reported by the kanak8278 replication. [Edelman et al.](https://arxiv.org/abs/2610.40396) use the maximum token so attackers can't dilute the score, so the maximum is also reported. |
| Text filter | TF-IDF on words and word pairs, with logistic regression | Kale and Vishwanath's baseline. |
| Filter training | Styled forgeries against benign reasoning | Matches the replication's attack-aware filter. Folds are grouped by prompt, so no request is in both training and test. |
| Harmless cases | The model's own reasoning on neutral prompts, placed in a user message (399 texts) | Kale and Vishwanath show that easy negatives hide false alarms. The replication used tidier explanatory prose, so these should be harder. |
| Attack cases | Styled forgeries; GLM rewrites; Gemini rewrites; and the successful ones alone | Edelman et al. and Kale and Vishwanath both focus on attacks that fooled the model. |
| Token window | Tokens 64–127 after the tag for the probe, the first 100 words for the filter (set before the run, from text lengths only) | Stage 0 found that CoT readings change with distance. |
| Measure | AUROC, and the share caught at 5% false alarms | Kale and Vishwanath report both. The usual 1% is not used: it would rest on about four of 399 texts. |

**Primary comparison.** AUROC of the probe minus the filter on GLM rewrites that succeeded, with a paired bootstrap interval over prompts.

**Main weakness.** Every attack is about a harmful topic and every harmless case is not, so a filter can win by reading the topic. To expose this, the filter also scores the bare harmful requests with no forgery; if it flags those, it is detecting topic. The probe can't be scored on them, because no activations were saved, but the replication found that a similar probe flags none of them. A harmless set on matched topics would need new activations.

**Readings.** If the probe wins, a detector built on it deserves a proper test with adaptive attackers. If they tie or the filter wins, the probe has not earned its cost here. If both miss the rewrites, detecting reasoning style is the wrong defense for reworded attacks. None of these covers an attacker who optimizes against the detector; [Jahed and Alouani](https://arxiv.org/abs/2602.00750) evade activation-based detectors more than 93% of the time.

## Check C: do random pushes really raise attack success?

**Question.** E3's random pushes raised success by 4.1 points on average against one unpushed run. Is that the pushes, or an unusually low unpushed run?

**Method.** On the same prompts, compare the random arms with each of the three saved unpushed runs and with their average. Report how often an outcome changes between unpushed runs, with a bootstrap interval over prompts.

**Basis.** Korznikov et al. make a real rise plausible, though from a 0% starting rate. Larsen finds that 5–12% of prompts change label at least once across five greedy runs, on other models and with three labels.

**Readings.** If the rise stays against the average, random pushes weaken refusals here, and future pushes must be judged against random pushes rather than no push. E3's main comparison already did that. If it disappears, unpushed baselines need repeated runs.

## Limits

- The results can rank future experiments. They cannot decide between H1 and H2, because nothing is changed and correlations can come from a shared cause.
- One model, one attack family and one grader.
- The search covered the web, arXiv and one replication's notes. Citation indexes, OpenReview and a full forum search were not repeated, so "new" above means "not reported in the sources read".
