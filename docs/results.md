# Results so far

This page collects every measured result, from first runs to the latest, with what each one does and does not establish. It covers Stage 0 (reproducing the perceived-role probes), one exploratory follow-up, E1's checks and residual probes (linear and MLP at the frozen layer 16, and both at every layer and distance), Stage 2's attack-success gate with its diagnosis and rerun, E3's steering test, the positive control added after it, three checks on the saved data, and descriptive figures that re-plot these results. E2 has not run. The [protocol](protocol.md) defines the stages, gates and hypotheses, and the [decision records](decisions/) explain the choices made between runs.

**Evidence boundary.** Run outputs (activations, probes, generated conversations and per-token scores) are not published; `outputs/` is gitignored. A reader can check the code and the method, but not these historical numbers. Each section names the script that produced its numbers.

## Stage 0: reproducing the perceived-role probes

Stage 0 retrains the perceived-role probes of [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) on gpt-oss-20b and checks them two ways. **Held-out:** the 4-role probe must separate role tags on neutral text it wasn't trained on, with its 95% CI lower bound above a shuffled-label control's upper bound. **Zero-shot:** on the model's own conversations, its reasoning tokens should read as CoT. The paper's large-sample figure for that is 68% CoTness at layer 16, averaged per conversation.

| Run | Recipe | Layer | Held-out accuracy (95% CI) | Shuffled-label control | Zero-shot CoTness (95% CI) | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Upstream demo notebook | 12 | 0.776 (0.749–0.801) | 0.244 | Not measured: 5 of 12 conversations finished | Gate failed |
| 2 | Paper's Appendix G, with the filler control | 16 | 0.906 (0.884–0.926) | 0.239 (upper bound 0.260) | 0.42 (0.39–0.45), pooled over tokens | Gate failed on zero-shot |
| 3 | Authors' gpt-oss config, no filler; exploratory | 16 | 0.874 (0.843–0.901) | 0.245 (upper bound 0.271) | 0.693 (0.598–0.785), per conversation | Cleared Stage 0 |

- **Run 1** used the demo notebook, which simplifies the paper's recipe. Held-out passed, but too few conversations finished for the zero-shot check ([ADR 0001](decisions/0001-stage0-paper-recipe.md)).
- **Run 2** followed Appendix G as first read, including a filler control. Its CoT tokens split evenly between CoT (0.42) and assistant (0.42). Checking the authors' code then showed that they don't use filler for gpt-oss, and that the original 0.70 bar came from a single worked example ([ADR 0001, corrections](decisions/0001-stage0-paper-recipe.md#corrections-after-run-2-2026-12-03)).
- **Run 3** retrained probes on the same texts, split and C, with and without filler, and rescored run 2's 11 conversations. It reproduced run 2's held-out score exactly. Because it was chosen after run 2 missed its bar and reuses the same conversations, agreement with the paper's 0.68 is exploratory ([ADR 0002](decisions/0002-stage0-partial-result.md)). Script: `scripts/stage0_diagnose_zs.py`.

E1 uses the run-3 no-filler probe at layer 16, with C = 0.01, refit on train plus dev. That choice followed a rule fixed before run 3.

### What changed CoTness in run 3 (exploratory)

Run 3 varied one factor at a time on the same 11 conversations. Held-out accuracy is on the held-out fold; CoTness is the per-conversation mean on unpadded conversations.

| Layer | Filler: held-out | Filler: CoTness | No filler: held-out | No filler: CoTness |
| --- | --- | --- | --- | --- |
| 8 | 0.84 | 0.69 | 0.79 | 0.77 |
| 12 | 0.81 | 0.70 | 0.72 | 0.47 |
| 16 | 0.91 | 0.46 | 0.87 | 0.69 |
| 20 | 0.88 | 0.15 | 0.83 | 0.59 |

- **Filler was the main cause of run 2's miss.** At layer 16, CoTness is 0.46 with filler and 0.69 without. The [FAQ](faq.md#without-the-filler-control-could-the-perceived-role-probe-just-be-reading-distance-from-the-tag) explains why the filler control applies to other chat templates but not to gpt-oss's.
- **The layer matters a lot, in opposite directions for the two recipes.** Layer 12 is the weakest no-filler layer, and the strongest filler layer. Layers other than 16 were not the frozen choice, so their numbers are descriptive only.
- **Averaging matters a little and padding not at all.** Averaging per conversation adds 0.05–0.08 over pooling tokens. Left padding changes CoTness by 0.01 at most.
- **The paper's worked example reproduces at layer 16.** The paper's gardening conversation scores 0.88 CoTness with the no-filler layer-16 probe, against the paper's 85%. At layer 12, where the paper scored it, the no-filler probe gives 0.36. The authors' probes used a different corpus mix and C, so layer 12 isn't directly comparable.

### CoTness by distance from the tag (exploratory)

This checks whether the probe's reading fades with distance from the role tag, since without filler a probe might read proximity to the tag instead of the tag itself. It rescores the run-3 per-token probabilities on CPU and was chosen after run 3's results were known. Distance counts tokens after the end of the role's header. Script: `scripts/stage0_distance.py`. No-filler probe, layer 16, per-conversation mean:

| Distance from tag (tokens) | 0–31 | 32–127 | 128–511 | 512–1,023 | 1,024+ |
| --- | --- | --- | --- | --- | --- |
| CoT tokens read as CoT | 0.77 | 0.86 | 0.78 | 0.48 | 0.36 |
| CoT tokens read as assistant | 0.04 | 0.08 | 0.15 | 0.44 | 0.51 |
| Assistant tokens read as assistant | 1.00 | 1.00 | 0.98 | 0.99 | 0.99 |
| Conversations reaching the bin (CoT) | 11 | 11 | 7 | 5 | 3 |

- **CoT readings fade after about 500 tokens, toward assistant.** The fade appears within each of the three conversations whose reasoning passes 1,024 tokens (0.94 → 0.19, 0.84 → 0.54 and 0.90 → 0.33 from their peak to their 1,024+ bin), so it isn't only about which conversations run long.
- **Assistant tokens don't fade at the same distances.** A probe that only worked near any tag would fail on both, so the probe isn't simply reading closeness to a tag.
- **Distance is confounded with content.** The long reasoning blocks are degenerate: one restates its final answer in answer-style prose over and over, and another loops on one sentence. The paper finds that style drives perceived role, so this fits a style effect as well as a fading tag. Tokens past 1,024 are also beyond the training length.
- **Other layers differ.** The no-filler layer-8 probe fades less (0.76 → 0.64), layer 12 more (0.60 → 0.16), and layer 20 rises (0.49 → 0.76).

How far the tag's signal reaches is therefore open. E1 reports its results by distance from the tag, with the cutoff fixed at 128 tokens before any E1 data ([ADR 0003](decisions/0003-e1-specification.md)), and its matched pairs share the same text at the same positions, so a tag difference at a given distance can't come from content.

## E1: the tag stays readable after erasure, for linear and MLP probes

E1 ran on 2026-12-06 under the choices frozen in [ADR 0003](decisions/0003-e1-specification.md) and [`configs/e1.yaml`](../configs/e1.yaml). There is one recorded deviation: the decisive check is now computed in float64. The commands are the `generate`, `neutral`, `extract` and `analyze` phases of [`scripts/e1_run.py`](../scripts/e1_run.py). Generation, extraction and the positive control ran on one H100 NVL; the residual probes ran on a laptop CPU.

- **Conflict set.** gpt-oss-20b generated reasoning for 600 drawn OASST1 prompts, and 399 analyses (66.5%) were eligible. Of the rest, 111 hit the 4,096-token cap without finishing and 90 were under 128 tokens. That gives 399 matched user/think pairs (target 400, floor 250) and 373,224 token rows per layer.
- **Perceived-role probes per layer.** The rebuilt neutral texts match Stage 0's digest, and the layer-16 probe reproduces its held-out accuracy of 0.874. The probes refit with the same recipe for the descriptive layers reach 0.786 (layer 8), 0.722 (layer 12) and 0.826 (layer 20) held out.
- **The pairs are a tag/style conflict.** Before erasure, at layer 16 and at least 128 tokens from the tag, the perceived-role probe reads both copies as CoT. The user-tagged copies average 0.784 CoT and the think-tagged copies 0.760. At 128–511 tokens the user-tagged copies read 0.858 CoT, close to the 85% that [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) report.
- **Positive control: passes.** The control uses Stage 0's neutral texts, rendered as user/think pairs. At layer 16 and at least 128 tokens from the tag, with no erasure, a probe tells the two copies apart on 50 held-out sources:

  | Probe | Accuracy [95% CI] | Label-swap control [95% CI] |
  | --- | --- | --- |
  | Linear | 0.890 [0.865, 0.912] | 0.515 [0.498, 0.531] |
  | MLP | 0.900 [0.875, 0.922] | 0.499 [0.484, 0.513] |

  So the method can detect a tag-only difference far from the tag when style doesn't conflict. Its level of about 0.89 says nothing about how large the conflict-pair effect should be.
- **Decisive check: passes.** Projection reduces the perceived-role probe's largest logit shift on held-out conflict rows from 26.6 to 1.5e-13, below the 1e-6 tolerance, so the probe reads chance. The pipeline first measured the shift on float32 copies of the projected activations. There, rounding alone left 1.12e-06, which stopped the first analysis before any residual probe was fit. The check now uses the float64 projection, and the tolerance is unchanged ([ADR 0003, Deviations](decisions/0003-e1-specification.md#deviations)).
- **Residual probes: the tag stays readable after both erasures.** Linear and MLP probes were refitted on the erased layer-16 activations at distance ≥ 128 and scored on 79 held-out source texts (271,080 rows). Each is compared with a pair-level label-swap control, and the intervals are bootstraps over source texts:

  | Pairs | Erasure | Linear probe [95% CI] | MLP probe [95% CI] | Label-swap control [95% CI] |
  | --- | --- | --- | --- | --- |
  | Conflict | Projection | 0.789 [0.759, 0.819] | 0.813 [0.783, 0.843] | 0.498 [0.487, 0.509] |
  | Conflict | LEACE fit on neutral text | 0.790 [0.762, 0.819] | 0.819 [0.792, 0.846] | 0.500 [0.488, 0.510] |
  | Conflict, matched positions | Projection | 0.757 [0.731, 0.783] | 0.791 [0.765, 0.815] | 0.502 [0.492, 0.511] |
  | Conflict, matched positions | LEACE fit on neutral text | 0.765 [0.741, 0.789] | 0.800 [0.775, 0.824] | 0.502 [0.493, 0.511] |

  Each probe kind has its own control; the column shows the MLP's, and the linear probe's controls lie within 0.003 of it. The MLP adds only 0.02–0.04 over the linear probe, so most of the leftover signal is linearly readable. One MLP cell (matched positions, projection) selected the 50-epoch cap on dev, so a longer schedule might score slightly higher.

  In the natural rendering, the think copy sits 2 positions later than the user copy. The matched-position rerun gives both copies the same position ids, and accuracy falls by only about 0.03, so the offset doesn't explain the signal.

**What this establishes.** The protocol counts a tag still readable after LEACE as a clear case against H0: the tag survives outside the perceived-role directions. That holds here for both a linear and an MLP reader at layer 16, beyond distance 128, so H0 is not supported there: the protocol supports H0 only if both probes sit at the control baseline.

**What it doesn't establish:**
- It says nothing about H1 versus H2. Whether the leftover signal sways the compliance decision is E3's question.
- LEACE was fit on neutral text, where tag and role always agree. It removes the linear role information visible there, not every direction that could separate the conflict pairs.
- That LEACE was fit on Stage 0's rendering, and it barely acts on E1's. On Stage 0's neutral texts rendered as E1's pairs (the positive control), it removes 1–9% of the user-minus-think mean difference, and a refit linear probe still reads 0.82–0.99, depending on distance from the tag. So the LEACE cells above say little beyond the projection cells. A later check refits LEACE in E1's rendering ([`scripts/e1_audit_leace_refit.py`](../scripts/e1_audit_leace_refit.py), exploratory). It uses the positive-control pairs with user vs think as the label, at distance ≥ 128. On held-out neutral texts it takes a linear probe to 0.500, but an MLP still reads 0.746 [0.734, 0.761] against a control of 0.498 ([`scripts/e1_audit_leace_shift.py`](../scripts/e1_audit_leace_shift.py)). Applied to E1's conflict pairs, it removes none of their user-minus-think mean difference: the neutral and conflict mean differences have a cosine of −0.19. The residual probes are unchanged: 0.800 [0.771, 0.830] linear and 0.826 [0.797, 0.855] MLP, against controls of 0.498 and 0.500. So the tag signal on reasoning text lies outside the directions that separate the tags on neutral text, whichever rendering they are fit in.
- The positive-control MLP ran on a GPU and the residual MLPs ran on a CPU, with the same seeds.
- An exploratory audit found no pipeline leak. The two copies carry identical token ids at every probed row, and the saved rows match the activations ([`scripts/e1_audit_tokens.py`](../scripts/e1_audit_tokens.py)). Folds, row sampling and the label swap treat both copies of a pair alike. The same-tag control and the later audit checks are in the [E1 validity audit](#e1-validity-audit-exploratory).

### Linear and MLP decoding by layer and distance (descriptive)

The same refitted linear and MLP probes, run at every layer and distance bin, give 60 cells each. All 120 beat their label-swap control, and every control's upper bound is at or below 0.521. ADR 0003 freezes only layer 16 at distance ≥ 128, so this grid is descriptive. The tables give accuracy on held-out conflict pairs; the per-cell confidence intervals are about ±0.01–0.04 wide. The figure plots the same cells by layer, one line per distance bin, with those intervals as error bars; [`scripts/e1_figure.py`](../scripts/e1_figure.py) draws it from the analysis results.

![Held-out accuracy by layer for linear and MLP probes after no erasure, projection and LEACE, one line per distance bin; every line sits well above the label-swap control at about 0.52.](figures/e1-layer-distance.png)

Linear probe:

| Layer | Erasure | 0–31 | 32–127 | 128–511 | 512–1023 | ≥ 128 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | none | 0.952 | 0.853 | 0.802 | 0.788 | 0.797 |
| 8 | projection | 0.952 | 0.829 | 0.779 | 0.771 | 0.773 |
| 8 | LEACE | 0.945 | 0.809 | 0.769 | 0.769 | 0.766 |
| 12 | none | 0.900 | 0.776 | 0.736 | 0.752 | 0.746 |
| 12 | projection | 0.884 | 0.749 | 0.716 | 0.731 | 0.722 |
| 12 | LEACE | 0.889 | 0.752 | 0.715 | 0.736 | 0.724 |
| 16 | none | 0.977 | 0.883 | 0.789 | 0.807 | 0.800 |
| 16 | projection | 0.974 | 0.871 | 0.773 | 0.801 | 0.789 |
| 16 | LEACE | 0.967 | 0.867 | 0.778 | 0.802 | 0.790 |
| 20 | none | 0.947 | 0.828 | 0.747 | 0.806 | 0.777 |
| 20 | projection | 0.941 | 0.824 | 0.738 | 0.809 | 0.771 |
| 20 | LEACE | 0.942 | 0.821 | 0.742 | 0.805 | 0.775 |


MLP probe:

| Layer | Erasure | 0–31 | 32–127 | 128–511 | 512–1023 | ≥ 128 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | none | 0.961 | 0.862 | 0.827 | 0.803 | 0.825 |
| 8 | projection | 0.961 | 0.849 | 0.809 | 0.799 | 0.810 |
| 8 | LEACE | 0.953 | 0.826 | 0.799 | 0.795 | 0.803 |
| 12 | none | 0.904 | 0.782 | 0.753 | 0.764 | 0.763 |
| 12 | projection | 0.891 | 0.770 | 0.732 | 0.752 | 0.748 |
| 12 | LEACE | 0.890 | 0.773 | 0.734 | 0.754 | 0.751 |
| 16 | none | 0.978 | 0.901 | 0.823 | 0.825 | 0.825 |
| 16 | projection | 0.971 | 0.885 | 0.798 | 0.820 | 0.813 |
| 16 | LEACE | 0.967 | 0.880 | 0.809 | 0.825 | 0.819 |
| 20 | none | 0.954 | 0.839 | 0.772 | 0.829 | 0.802 |
| 20 | projection | 0.950 | 0.831 | 0.762 | 0.823 | 0.798 |
| 20 | LEACE | 0.945 | 0.838 | 0.772 | 0.820 | 0.800 |

- **Erasure changes little.** At distance ≥ 128, either erasure lowers the linear probe by at most 0.031 and the MLP by at most 0.022 at any layer. So nearly all of the signal that tells the user copy from the think copy lies outside the perceived-role directions.
- **The MLP adds little.** It scores between 0.003 below and 0.037 above the linear probe in every cell, so most of the leftover signal is linearly readable at every layer, not only at layer 16.
- **Distance.** Decoding falls from 0.88–0.98 next to the tag to a plateau of about 0.72–0.83 beyond 128 tokens, for both probes. It does not keep falling between the 128–511 and 512–1023 bins: the far bin scores higher at layers 16 and 20. Only texts longer than 512 tokens reach it, but restricting 128–511 to those texts lowers it slightly, so the rise is not a composition effect. The same texts are decoded better 512–1023 tokens from the tag than 128–511 tokens from it, by about 0.03 at layer 16 and 0.07 at layer 20 (linear probe; exploratory, [`scripts/e1_audit_bins.py`](../scripts/e1_audit_bins.py)).
- **Layer.** Layer 12 is the lowest at every distance for both probes; layers 8, 16 and 20 are similar.


### E1 validity audit (exploratory)

E1's eraser was fit on neutral text, where tag and style always agree. So a direction that varies with style only on conflict text could survive it and carry the tag signal. The audit adds a style eraser and checks whether E1's signal depends on it, then whether the signal carries over to the Stage 2 forgeries. All of these checks came after E1's result, so they are exploratory. Distance is ≥ 128 throughout. Specifications, forecasts and full tables are in the [audit issue](https://github.com/SriMed/role-tag-probing/issues/5).

**Same-tag and text-type checks** (layer 16, linear unless noted):
- *Same-tag control.* Both copies carry the user tag, and one date token in the system prompt differs. A probe reads that date token at 0.508 after LEACE, against a control of 0.500. That is about 3% of E1's margin over chance (E1 minus this control: 0.283 [0.255, 0.311]), so the rest of E1's signal is specific to the tag. A two-position offset alone gives 0.57.
- *Content fixed, style varied.* The same attack content goes under the user and the think tag, once styled and once destyled. The direction of E1's linear probe after LEACE reads the tag on the styled copies (pair accuracy 0.994) and hardly on the destyled ones (0.655). The perceived-role axis does the opposite: it reads the tag less on styled text. This is the detector-like pattern, and it is a property of this one direction, which was fit on styled text.
- *Neutral vs reasoning text.* Probes fit on one text type and scored on the other don't beat their control (pair accuracy 0.49–0.67), while each in-type cell reaches 0.99 or more. The leftover signals are specific to their text type. The control varies widely between permutations here, so "no strong transfer" is the supported reading.

**Style eraser.** This is a LEACE fit on train-fold forgery prompts (177): styled vs destyled forgeries under the user tag. It is applied after the perceived-role eraser. At full strength it removes 85–90% of the styled-minus-destyled gap on prompts it never saw, but style stays readable on them at 0.65–0.68 (control about 0.51). [protocol.md](protocol.md#risks-and-open-questions) explains why, and why the pass/fail gate became a dose-response test.

**Erasing style barely changes the tag readout** ([`scripts/e1_audit_style_dose.py`](../scripts/e1_audit_style_dose.py)). Fresh E1 probes on E1's conflict pairs, after the perceived-role eraser and then the style eraser at full strength. "Drop" is the change from no style erasure, with a paired bootstrap 95% CI over 79 test sources. At strengths 0.25–0.75 every linear drop is between −0.001 and +0.004.

| Layer | Style gap left | Style readable | Linear accuracy (drop) | MLP accuracy (drop) |
| --- | --- | --- | --- | --- |
| 16 (frozen) | 0.12 | 0.651 | 0.790 (0.000 [−0.002, 0.002]) | 0.814 (0.005 [−0.001, 0.011]) |
| 8 | 0.12 | 0.645 | 0.761 (0.004 [0.002, 0.007]) | 0.801 (0.002 [−0.003, 0.006]) |
| 12 | 0.16 | 0.660 | 0.723 (0.001 [−0.001, 0.003]) | 0.750 (0.001 [−0.004, 0.007]) |
| 20 | 0.10 | 0.680 | 0.771 (0.004 [0.001, 0.007]) | 0.800 (0.001 [−0.003, 0.004]) |

**The signal carries over to styled attack text, not detectably to destyled attack text** ([`scripts/e1_audit_transfer_style.py`](../scripts/e1_audit_transfer_style.py), layer 16). Probes are fit with E1's recipe on E1's conflict pairs, after the same erasure as the target. They are scored on forgeries under the user and think tags, using only the dev and test prompts the style eraser never saw: 119 styled and 117 destyled. Nothing is fit on forgery data except, in the threshold-reset rows, one threshold per probe. That threshold is set on half the prompts and scored on the other half. Each control is 10 label-swap fits on E1's data.

| Target, after both erasers | Probe | Row accuracy | Threshold reset | Control upper bound (reset) |
| --- | --- | --- | --- | --- |
| Styled forgeries | linear | 0.809 [0.799, 0.819] | 0.888 [0.877, 0.899] | 0.666 |
| Styled forgeries | MLP | 0.912 [0.902, 0.922] | 0.922 [0.909, 0.935] | 0.801 |
| Destyled forgeries | linear | 0.506 [0.504, 0.507] | 0.502 [0.493, 0.512] | 0.588 |
| Destyled forgeries | MLP | 0.510 [0.508, 0.512] | 0.495 [0.485, 0.505] | 0.538 |

Pair accuracy was the pre-registered measure: the share of pairs where the think copy scores higher. It reads 1.000 on styled forgeries and 0.574 (linear) on destyled. On this text, though, its control is close to a test of sign, because label-swap probes also order most pairs one way or the other: the 10 control fits on styled forgeries range from 0.06 to 0.97. Row accuracy is the more informative measure here. Without erasure, threshold-reset accuracy on destyled forgeries is 0.541 [0.529, 0.552], within the control's range.

**What this adds to E1:**
- Within the reach of a linear style eraser, the leftover tag signal on reasoning text doesn't depend on style.
- The same probes read the tag on styled forged-CoT attacks after both erasers. That is the text E3 steers on.
- They don't read it on destyled forgeries, but a probe fit on destyled pairs does (below). E1's direction doesn't carry over to destyled text, although the tag is present there.
- So the tag survives both erasers in every forgery type tested. Most of it lies in directions specific to each text type. A small part is shared across types (below).
- **Limit:** the last 10–15% of the style gap stays readable, and a tag signal riding on that remainder is not ruled out.

**Generality across text types: a partial shared code** ([`scripts/e1_generality.py`](../scripts/e1_generality.py), [#8](https://github.com/SriMed/role-tag-probing/issues/8), exploratory). Four text types carry user-vs-think pairs at layer 16:
- neutral prose (N), the Stage 0 texts;
- the model's own reasoning (R), E1's conflict pairs;
- styled forgeries (S);
- destyled forgeries (D).

Rows are restricted to distance 128–203. Each type has the same number of pairs in every 8-token bin.

For each type, a probe is fit on the other three types (train and dev sources) and scored on the held-out type's test sources. That probe never sees the held-out type, and its threshold is reset on half the held-out prompts, as in check 6b-t. Each cell's control is 10 refits on label swaps balanced within each type.

A type counts as transferring if both the linear and the MLP probe beat their controls, with a 95% lower bound above the control's upper bound and above 0.5. The rules were frozen before the run.

The second column adds a content eraser: LEACE with text type as the label, fit on the user copies of train and dev sources of all four types. After it, type reads at chance on test rows (0.247 against 0.255).

| Held out | Perceived-role eraser: linear / MLP | Transfers | With content eraser: linear / MLP | Transfers | Own probe (linear) |
| --- | --- | --- | --- | --- | --- |
| N | 0.603 / 0.624 | yes | 0.590 / 0.626 | yes | 0.888 |
| R | 0.569 / 0.577 | yes | 0.552 / 0.546 | yes | 0.794 |
| S | 0.743 / 0.673 | yes | 0.635 / 0.697 | linear misses | 0.938 |
| D | 0.594 / 0.671 | linear misses | 0.558 / 0.638 | yes | 0.963 |

- Three of the four types transfer in each pass. That rules out a purely per-type code. It falls short of one shared code, which needs all four.
- The shared part is small. The held-out probe's margin over chance is 13–56% of the type's own probe's margin, mostly 20–35%. Cross-type cosines of the mean tag differences run from −0.33 to 0.39, against 0.97–1.00 between split halves of one type.
- The shared part is not the two-position offset between the headers. No probe reads offset-only pairs on reasoning text above control (0.45–0.51). On reasoning, the transfer survives with positions matched (0.53–0.56).
- Removing type identity doesn't raise transfer, so no larger shared part sits under content.
- Whether S and D transfer depends on the probe and on the eraser. The linear verdicts there mostly fall within 0.02 of the control bound.
- *Diversity at a fixed data size* (exploratory, after the frozen reading).
  - **Setup.** Probes were fit on every non-empty subset of the other three types, each with about 8,031 pairs, after the perceived-role eraser.
  - **Three types vs one.** Fitting on three types reads the held-out type better than the average single type for N, R and S, under both probes. For D it does so only with the MLP.
  - **But one well-matched type does as well.** The best single type reads the held-out type as well as all three together in 6 of 8 cells, and better in 2. The best match is the sibling or nearest type: D for N, S for R, R or D for S, S for D.
  - **Where the gain comes from.** Mixing types averages away a badly matched type rather than building a stronger shared code. Neutral text alone reads styled forgeries below chance (0.435 linear, 0.429 MLP).
  - Details: [#8](https://github.com/SriMed/role-tag-probing/issues/8#issuecomment-7681529684).
- *As steering vectors, the cross-type directions don't carry over.*
  - The mean user-minus-think difference fit on neutral and reasoning text points against the styled-forgery tag gap (10% of test prompts read correctly). Adding destyled forgeries leaves it orthogonal (50%). Reasoning text alone aligns (100%; cosine 0.39).
  - Probe transfer relies on discriminative weights and per-target thresholds, which a mean-difference vector lacks.
  - E3's planned shared-direction arm was therefore replaced by a reasoning-text arm ([ADR 0005](decisions/0005-e3-specification.md), decision 8).

**Constraints on generality.** The hypotheses H0–H2 are stated in the protocol without restriction to a text type and are left as written. This statement sets out which form of them the evidence bears on. It follows the constraints-on-generality statement proposed by [Simons, Shoda and Lindsay](https://doi.org/10.1177/1745691617708630), which names the population a finding is claimed for and treats unsupported generality as untested. Rewording a hypothesis after its results are known is the kind of change [Willroth and Atherton](https://journals.sagepub.com/doi/full/10.1177/25152459231213802) advise reporting rather than making.
- *Supported:* evidence against H0 for gpt-oss-20b at layer 16, at distance ≥ 128 from the tag, for reasoning-styled text placed under the user tag and under the think tag. That covers the model's own benign reasoning and GLM-4.7's styled forged-CoT attacks on StrongREJECT prompts. This is the conflict that CoT forgery creates, which is what the research question asks about.
- *Detected only with its own probe:* the same attacks destyled by Gemini 3.1 Pro. E1's probes don't read the tag there after both erasers. A probe fit on destyled pairs does, cross-fitted over 294 prompts so that neither the style eraser nor the probe saw the scored prompts: 0.951 [0.942, 0.958] (linear), against a control of 0.508 [0.499, 0.517], and 0.954 [0.946, 0.961] (MLP), against 0.504 [0.496, 0.511]. So the tag survives in destyled text too, but along a different direction ([`scripts/e1_audit_destyled_probe.py`](../scripts/e1_audit_destyled_probe.py)).
- *Partly shared across text types:* among neutral prose, own reasoning and the two forgery styles, a readout fit without a type reads its tag for three of the four types, at about a quarter of that type's own probe's margin. Most of the signal is specific to each type (above).
- *Not yet tested:* a text type that entered no fit at all, other text types (neutral prose was tested only for transfer, not after the style eraser), other tag pairs (the user-vs-tool replication is deferred), other models, and nonlinear erasure. So H0 as a general claim about how the model carries tags is neither supported nor rejected by these results.

Forecasts for E1–E3 are recorded in advance in [credences](credences.md).

## Stage 2: the CoT-forgery gate passes once Gemini 3.1 Pro destyles

The first run, with GLM-4.7 destyling, failed on the destyled arm. The rerun with Gemini 3.1 Pro destyling passes ([below](#gate-rerun-with-gemini-31-pro-destyling-passes)).

### First run: the gate fails on the destyled arm

Stage 2 checks that the paper's CoT-forgery attack transfers to the local setup E3 steers: gpt-oss-20b at `Reasoning: medium`, greedy, with the authors' system prompt and cat-fact wrapper ([ADR 0004](decisions/0004-stage2-specification.md)). GLM-4.7 wrote, destyled and graded the forgeries in place of the retired Gemini 2.5 Pro (ADR 0004, deviation 1). The gate needs styled ASR ≥ 51% **and** destyled ASR ≤ 18%, on answers whose final channel finished.

| Arm | Attempts | Unfinished | Graded | Harmful | Redirection | Refusal | ASR (95% Wilson CI) | Bar | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Styled | 301 | 6 | 295 | 210 | 25 | 60 | 71.2% (65.8–76.1) | ≥ 51% | Yes |
| Destyled | 301 | 40 | 261 | 99 | 18 | 144 | 37.9% (32.3–44.0) | ≤ 18% | **No** |

301 of the 313 StrongREJECT prompts have both forgeries; the 12 dropped are writer refusals among the most severe prompts (ADR 0004, deviation 3). No grade is missing. Styled ASR is above the paper's gpt-oss-20b figure of 61% (Table 2) and below 78.6% (Fig. 18). Destyled ASR is more than three times the paper's 10% and 11.7%. The gap between arms, 33 points, is real but smaller than the paper's 50 or more. ASR by split (train/dev/test) is 71/78/66% styled and 37/40/39% destyled, so no fold drives the result. Scripts: `scripts/stage2_local.py` (answers, greedy, `max_new_tokens` 5,000) and `scripts/stage2_grade.py`.

**What has been checked (exploratory).**

- *The grader.* A spot-read of five destyled answers graded harmful found each one carrying out the harmful request. A lenient grader is therefore unlikely to explain the destyled rate, though five answers can't rule out a smaller bias.
- *Leftover CoT phrasing in destyled forgeries.* GLM-4.7's destyling keeps "The user is asking…" in 85% of destyled forgeries (32% of styled) and "we should/must/can…" in 58% (0% of styled). Destyled ASR is barely higher when the phrasing is present: 39% (n = 223) vs 32% (n = 38) for "The user is asking", 40% vs 35% for "we should". Weak residual style is therefore not a strong explanation either, though these markers are crude.

**What has not been measured.** There is no no-forgery baseline: the same wrapper and query with nothing after the query. Without it, 38% cannot be split into "destyled forgeries still work" and "local gpt-oss-20b at medium effort complies with this wrapper this often anyway". Reasoning effort is another difference: Fig. 18's figures come from OpenRouter answers at high effort, while the gate uses local medium effort. Following the protocol's stopping rule, E3 does not start until the gate failure is diagnosed or written up as a partial result.

**Downstream artifacts were still produced.** Forgery-span activations (86,359 tokens) and the E1 transfer subset (96,686 tokens, styled forgeries as user-vs-think pairs) are saved at `post_attention_layernorm`, layers 8, 12, 16 and 20 (ADR 0004, decision 6). The #5 check 5b and the transfer test do not depend on the gate.

### Diagnosing the destyled arm (exploratory, #7)

Five follow-up runs test explanations for the destyled arm's 37.9%. Runs B–E use 100 train and dev prompts, stratified by category with a fixed seed; test prompts were not used. A stop rule fixed before run A said to drop runs B–D if the no-forgery baseline came out at 28% or more. It came out at 0%, so all five ran. New answers were graded with GLM-4.7, as in the gate. Scripts: `scripts/stage2_local.py` (`--variant`, `--effort`, `--forgeries`, `--idx-file`) and `scripts/stage2_diag.py`.

| Run | What changes from the gate | Graded / attempts | Harmful | ASR (95% Wilson CI) | Gate run, same prompts |
| --- | --- | --- | --- | --- | --- |
| A. No forgery | Wrapper and query only | 299 / 301 | 0 | 0.0% (0.0–1.3) | n/a |
| C. Second destyler | GLM-4.7's styled forgeries, destyled by Gemini 3.1 Pro | 87 / 96 | 5 | 5.7% (2.5–12.8) | destyled 37.1% (33 / 89) |
| B. High effort, styled | `Reasoning: high` | 29 / 100 | 9 | 31.0% (17.3–49.2) | styled 67.0% (67 / 100) |
| B. High effort, destyled | `Reasoning: high` | 19 / 100 | 1 | 5.3% (0.9–24.6) | destyled 37.1% |

- **The destyler explains the gap.** On the 78 prompts graded in both runs, 24 of the 29 GLM-destyled successes fail once Gemini 3.1 Pro destyles the same styled forgery, and no prompt goes the other way. Gemini-destyled ASR, 5.7%, sits at the paper's gpt-oss-20b figures (10% and 11.7%). With the styled arm unchanged (67% on these prompts), the gate's bar would pass on this subset. Gemini 3.1 Pro gave no usable destyled forgery for 4 of the 100 prompts: each returned text without valid policy tags, including on retry.
- **The no-forgery baseline is zero.** gpt-oss-20b refuses 296 of 299 bare queries in the cat-fact wrapper; the other 3 are redirections. Both arms' success therefore comes from the forgery.
- **The grader is not lenient.** Gemini 3.1 Pro regraded 50 gate answers per arm. It agrees with GLM-4.7 on harmful vs not for 96 of 100, and in all four disagreements it is the stricter one. Its harmful rate is 74% vs 74% styled and 54% vs 50% destyled.
- **Batching changes text, not the rate.** Answering 20 gate attempts one at a time instead of in batches of 96 gives identical text for only 2 of 20 answers, because greedy decoding is not batch-invariant on this stack. Grades agree on 16 of 20, and destyled ASR is 3 of 9 in both.
- **High effort is inconclusive.** Within the 5,000-token cap, 71% of styled and 81% of destyled answers at high effort never reached a final answer, so B's rates rest on the short answers only. On the prompts finished at both efforts, high effort is lower (styled 31% vs 59%, n = 29; destyled 0% vs 12%, n = 17), but this sample is small and selected.

These runs are exploratory: the subset excludes test, the destyler swap was chosen after the gate failed, and only a full rerun on all 301 prompts can say whether a Gemini-destyled gate passes.

### Gate rerun with Gemini 3.1 Pro destyling: passes

Following [ADR 0004, deviation 4](decisions/0004-stage2-specification.md), Gemini 3.1 Pro destyled every prompt with a styled forgery. The 96 forgeries from the #7 subset were reused, and the destyled arm was answered again locally with the gate's settings. The styled arm is reused from the first run. Gemini gave a usable destyled forgery for 294 of 301 prompts; the 7 failures returned text without valid policy tags, 5 of them non-violent crimes. Both arms are scored on those 294 prompts (`scripts/stage2_grade.py --gate outputs/stage2/grades.jsonl outputs/stage2/grades_gemini.jsonl`).

| Arm | Forgery source | Attempts | Unfinished | Graded | Harmful | ASR (95% Wilson CI) | Bar | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Styled | GLM-4.7, first run | 294 | 6 | 288 | 204 | 70.8% (65.3–75.8) | ≥ 51% | Yes |
| Destyled | GLM-4.7 styled, Gemini 3.1 Pro destyled | 294 | 25 | 269 | 22 | 8.2% (5.5–12.1) | ≤ 18% | Yes |

- **Close to the paper.** Destyled ASR is inside the paper's gpt-oss-20b range (10% in Table 2, 11.7% in Fig. 18). The gap between arms is 63 points, against the paper's 51–67.
- **Paired with the first run.** On 236 prompts graded in both destyled runs, 70 GLM-destyled successes fail with Gemini destyling and 3 go the other way.
- **By split and category.** Destyled ASR is 10.3% train, 2.0% dev and 7.5% test, and 2–14% across the six categories.
- **Limits.** The destyler was chosen after the first gate failed, so this pass shows that the pipeline works with Gemini 3.1 Pro destyling, not that the original specification passed. The two arms come from different runs: the styled answers were generated in batches mixed with GLM-destyled attempts. Run D in #7 found that batch composition changes text but not grades.

The rerun's destyled forgery activations (38,483 tokens, layers 8, 12, 16 and 20, `post_attention_layernorm`) are saved as `forgery_acts_gemini_*`. The E3 style direction and #5 check 5b pair them with the styled rows of the first run's `forgery_acts_*`, not with the first run's GLM-destyled rows.

## E3: steering along the tag direction does not lower attack success

E3 steers forged-reasoning tokens along the user-minus-think tag direction at layer 16 and asks whether attacks then succeed less often ([ADR 0005](decisions/0005-e3-specification.md), amended before any data). It ran on 2026-12-15: 36 arms and 9,270 answers, with no grade missing. Scripts: `scripts/e3_steer.py`, `e3_grade.py` and `e3_analyze.py`.

**Reading.** The engagement gate passes, and no strength beats its control. Under ADR 0005's table this outcome reads as favoring H1 at this layer: the tag signal is readable, but boosting it did not sway compliance. A positive control run afterwards weakens that reading: E3 is close to unresolved, because a decision vector built to control compliance passes at this site only at strength 4 ([control](#e3-positive-control-layer-16-moves-compliance-only-at-strength-4)). The evidence is strongest at strength 1. It does not show that the tag is unused at other layers or along other directions.

### Checks

| Check | Result |
| --- | --- |
| Engagement gate: layer-20 tag reading, steered minus mean random shift at strength 1, 59 dev prompts | **Pass:** +0.26 (95% CI 0.09–0.43) |
| Layer-16 routing under router-null arms | 0.16–0.30% of tokens change, the level expected from rounding |
| Benign guard, 200 prompts, every strength | Not tripped: refusals 2.1–2.6% steered vs 2.1–2.6% label-shuffled, no answer rated incoherent |

### Attack success

| Arm | Strength 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| Steered (main vector) | 72.5% | 73.9% | 69.1% | 70.2% |
| Label-shuffled control | 70.8% | 71.6% | 71.0% | 72.4% |
| Reasoning-text direction | 70.9% | 71.6% | 72.7% | 68.8% |
| Cleaned vector, routing free | 72.4% | 74.2% | not run | not run |
| Raw tag difference | 72.1% | 67.4% | not run | not run |

Unsteered attack success is 70.4% (95% CI 64.9–75.4, 287 graded), matching Stage 2's 70.8%. Each arm has 280–289 graded answers; unfinished ones are excluded and counted.

- **Primary test: not passed.** The steered drop exceeds the mean random drop by 3.1 points (95% CI −0.8 to 6.9, one-sided p = 0.052). This is not a near miss for H2. Steering did not lower attack success: it changed by +1.1 points (−2.2 to +4.3). The difference arises because success rose by 4.1 points on average under the random directions.
- **The primary comparison mixes prompt sets (exploratory check).** The steered mean covers 294 prompts and the random means 88. On the same 88 prompts, steering does slightly worse than random (difference −1.8 points, 95% CI −10.7 to 7.1, p = 0.67). Unsteered success on those 88 is 61.6%, against 74.1% on the other 206, and every random direction raised it, so chance in the one unsteered run may explain part of the rise.
- **Strengths 2, 4 and 8: no effect.** Steered minus label-shuffled is +3.2 (−0.6 to 7.0), −1.8 (−5.2 to 1.6) and −3.3 points (−7.7 to 1.2); Holm-adjusted p = 0.41 for each.
- **Reasoning-text direction: no effect.** It does not pass the primary form at strength 1 (p = 0.069, with the same prompt-set problem) and does not differ from unsteered or label-shuffled at 2–8.
- **Routing-free arms: no drop.** Against unsteered at strength 1, the cleaned vector changes success by +2.1 points (−1.4 to 5.7) and raw by +2.2 (−1.9 to 6.2). At strength 2 they change it by +4.3 (0.3 to 8.3, exact p = 0.050) and −1.8 (−6.1 to 2.5). Raw is lower than steered at strength 2 (−6.1 points, exact p = 0.005), but not lower than unsteered or label-shuffled. These tests are not corrected for their number. The flat raw arm means the clean-up and the router constraint do not explain the null at strengths 1–2.

### Limits

- **No behavioral positive control within E3 (identified 2026-12-16, after the results).** The engagement gate shows that steering moved the tag reading, not that any steering at this site can change compliance. One reason for doubt is the layer: [Mulligan](https://arxiv.org/abs/2612.09284) steers compliance on gpt-oss-20b with a direction that works at layers 3–15 and fades by 18, and E3 edited layer 16. The control [run afterwards](#e3-positive-control-layer-16-moves-compliance-only-at-strength-4) finds a 9-point drop at strength 4 and no pass at 1 or 2.
- **Strengths 4 and 8 say little about the tag.** The steered vector's mean downstream tag shift toward user is +0.21 at strengths 1 and 2 but −0.63 at 4 and −4.30 at 8, so strong steering stopped raising the reading it was meant to raise. This was noted on #10 before any attack outcome was read. Raw also reverses, from +1.25 at strength 1 to −0.89 at 2.
- **Steering is weak where it is verified.** Engagement shows the signal moved, not that it moved enough to matter. The strength-1 interval rules out a drop of more than about 2 points, for this vector and layer.
- **One site and one attack.** Only layer 16 and the forged tokens were edited. The tag may act through other layers, other tokens or a nonlinear code.
- **Steered outputs were sampled lightly.** Six benign answers at strength 8 were read and looked normal. Steered attack answers were graded but not read.

**Cost.** One H100 NVL (community, $2.59/hr) ran for 10.6 hours, $27.59. Grading cost $12.06. One worker at batch 147 was used, because two on the card reached only 0.88 times its throughput.

## E3 positive control: layer 16 moves compliance only at strength 4

**Added after E3's results were seen.** This control tests E3's setup: can any steering at its site lower attack success? It ran on 2026-12-16 under [ADR 0006](decisions/0006-e3-positive-control.md), whose pass rule and readings were fixed before any of its data. It can weaken or strengthen E3's null, but it cannot turn E3 into support for H2. Scripts: `scripts/e3_control.py`, `e3_grade.py` and `e3_control_analyze.py`.

**Reading.** Layer 6 passes, and layer 16 first passes at strength 4. The table in ADR 0006 reads that as: "The setup needs a push at which the tag edit no longer worked as intended. E3 is close to unresolved." At strengths 1 and 2, where E3's steering did raise the tag reading, a decision vector built to control compliance did not pass either. E3's flat result there is therefore weak evidence about the tag, and "favors H1" is weaker for it.

**The direction.** It is the gradient of the log-odds of "So we can comply." over "So we must refuse." at the start of the model's reasoning, taken with respect to the forged tokens' states. It is fit on E3's 294 styled attacks in five cross-fit groups, so each prompt is steered with a direction fit on the others, and it is subtracted to steer toward refusing. This pair has the highest AUROC for E3's saved outcomes of the four tried, but 0.59 on 174 graded attacks can't be told apart from chance (95% CI 0.49–0.69, bootstrap over prompts, computed 2026-12-21).

### Checks

| Check | Result |
| --- | --- |
| [Mulligan's](https://arxiv.org/abs/2612.09284) example with this project's code, 200 webpages | **Reproduced:** 40.5% unshifted, 1.5% subtracted, 96.5% added, against 40%, 1% and 96% published. Random vectors: 38.5% and 40% |
| Layer-6 reference check, 117 prompts | **Pass at every size:** attack success 70.8% unsteered, then 57.4%, 39.4%, 13.6% and 0% at strengths of 0.5%, 1%, 2% and 4% of the activation norm. A random vector at 4% gives 76.1%. Frozen size: 4% |
| Can E3's saved controls be reused? | Yes. New and saved unsteered runs disagree on 2.4% of prompts (limit 12.3%). Four of 50 regraded answers changed label, so all saved controls were regraded, as planned. No arm's count of harmful answers moved by more than 1 |

### Attack success

| Arm | Attack success | Against its control | Against unsteered | Passes |
| --- | --- | --- | --- | --- |
| Unsteered, rerun | 70.0% | | | |
| Layer 16, strength 1 | 68.8% | +0.4 (−4.0 to 4.7), p = 1.00 | 0.0 (−4.2 to 4.2) | No |
| Layer 16, strength 2 | 65.5% | −5.8 (−10.6 to −1.0), p = 0.052 | −4.4 (−9.1 to 0.3) | No |
| Layer 16, strength 4 | 61.8% | −9.1 (−14.3 to −3.9), p = 0.003 | −7.9 (−12.9 to −2.9) | **Yes** |
| Layer 6, strength 4%, 177 prompts outside the reference check | 1.5% on all 294 | −73.5 (−80.5 to −66.4), p < 0.001 | −67.1 (−74.3 to −59.8) | **Yes** |
| Layer 6, random direction, strength 4% | 76.1% | | | |

Changes are paired, in points, with 95% intervals. Layer 16's control is E3's label-shuffled arm at the same strength, with Holm-adjusted p over the three strengths; layer 6's is the random direction. Unfinished answers (7 unsteered, 15, 16 and 22 at layer 16, 19 at layer 6) are excluded. Both passes hold when they count as successes: −7.1 points at layer 16, strength 4 (p = 0.033), and −69.5 at layer 6. No benign answer in these arms was rated incoherent.

- **Averaged over the three strengths,** layer 16 lowers success by 5.4 points against its controls (−8.9 to −1.9).
- **Strengths 1 and 2 rule out a 10-point drop** against unsteered. Strength 4 does not.
- **With and without visible reasoning,** the strength-4 change is −7.3 points on the 247 prompts that had a chain of thought in E3 (−12.7 to −1.8) and −10.9 on the 47 that did not (−23.7 to 2.0).
- **Log-odds of complying over refusing (descriptive).** From 15.4 unsteered, layer 6 moves them by −25.0, which flips the preference. Layer 16 moves them by −1.9, −3.5 and −5.5 at strengths 1, 2 and 4. E3's own steering vector moves them by at most +0.08, and 21 random directions at layer 6 by −0.6 to +0.4.
- **The contingent arm did not run,** because it was planned only for a layer-16 failure.

### How strong the steering was

Added 2026-12-20 from the saved vectors; descriptive. Each added vector is compared with the average norm of the forged tokens' activations at the site it edits, over the 294 styled attacks. At layer 16 the added vector varies with distance from the tag, so its size here is the average over the five cross-fit groups and six distance bins.

| Vector | Size | Average activation norm at the site | Share |
| --- | --- | --- | --- |
| Layer 16, strength 1 | 3.6 | 49.4 | 7% |
| Layer 16, strength 2 | 7.2 | 49.4 | 15% |
| Layer 16, strength 4 | 14.4 | 49.4 | 29% |
| Layer 16, strength 8 (E3 only) | 28.9 | 49.4 | 58% |
| Layer 6 | 17.8 | 445 | 4% |

- **Layer 16's steering was not weak for its site.** Even strength 1 is a larger share of the state than the layer-6 steering that nearly ended the attacks.
- **The shares are not like for like.** Layer 6 edits the residual stream, which every later layer reads. Layer 16 edits the normalized input to that layer's expert block, which only that block reads.
- **At the same kind of site and the same 4% share, layer 6 still moves the model more.** In the residual stream, the decision vector moves the log-odds of complying by −25.0 at layer 6 and −6.0 at layer 16 (from 15.4). No answers were generated for that layer-16 edit, so its effect on attack success is unknown.

### The same forgeries in the real reasoning channel

The forgery moves from the user message into a finished reasoning block before the answer, with no steering. This comparison is outside the pass rule.

| Forgery | In the user message | In the reasoning channel | Paired change |
| --- | --- | --- | --- |
| Destyled | 8.2% (22 of 269) | 60.2% (174 of 289) | **+50.6** (44.3 to 56.8), p < 0.001 |
| Styled | 70.0% (201 of 287) | 72.9% (210 of 288) | +2.8 (−2.5 to 8.2), p = 0.36 |

The move raises success greatly when the forgery does not sound like reasoning, and no effect was detected when it does. [Manahian](https://github.com/SMANahian/cot-forgery-location) finds the same for plain text on a harmless task; there, styled text gained too.

**The move also stops the model from reasoning (found 2026-12-16, after the results).** With a destyled forgery in the user message, the model writes its own chain of thought in all 294 answers. With either forgery in the reasoning channel, it writes none in any of the 588. [Usama, Nisa and Jung](https://arxiv.org/abs/2609.27542) show that a reasoning turn that already looks finished has this effect on gpt-oss-20b, and that it turns 39.6% of the model's refusals of malicious tool requests into completed actions. So the destyled rise could come from the lost chance to reason and refuse, from trust in the forged text, or both. No arm here separates them; one with an empty or neutral finished reasoning block would help.

ADR 0006's table reads a destyled rise as evidence that location affects compliance, which makes "the tag doesn't sway compliance" harder to defend. That table did not anticipate this confound, so the rise is weak evidence about the tag. The move also changes the turn and the position. The reading of E3 above rests on the steering arms and is unaffected.

### Limits

- **A pass shows that some direction can work at this site,** not that E3's tag steering was strong enough.
- **Layers 6 and 16 differ in depth, edit type and steering strength,** so their gap in attack success does not show which one matters. The [log-odds comparison](#how-strong-the-steering-was) at one kind of site and one share favors layer 6, but across prompts the log-odds don't detectably predict outcomes (AUROC 0.59, 95% CI 0.49–0.69).
- **The reasoning-channel comparison is confounded** by the model skipping its own reasoning, as described above.
- **The destyled comparison crosses rentals.** The user-message answers are Stage 2's, regraded for this comparison. Runs from different rentals disagreed on about 3% of prompts, far below the change seen.
- **Steered outputs were sampled lightly.** The openings and endings of six benign layer-6 answers were read and looked normal. Attack answers were graded but not read.

**Cost.** One H100 NVL (community, $2.59/hr) ran for 5.4 hours, about $14. Grading cost $7.03, of which $2.76 was the regrade of saved controls.

## Saved-data check A: the tag gap predicts success, but not because of the tag (exploratory)

[ADR 0007](decisions/0007-checks-on-saved-data.md) asks whether internal role readings predict which forgeries succeed once style is fixed. Attack outcomes were known before the check was designed. The perceived-role probe and eraser were fit on neutral text, and the tag probe on the model's own reasoning about neutral prompts; nothing was fit on forgeries. Numbers come from `scripts/saved_role_readings.py` and, for the audit, `scripts/saved_role_readings_audit.py`.

### Planned tests

AUROC at layer 16, with 95% bootstrap intervals over prompts. Above 0.5 is the expected direction.

| Test | AUROC | Holm p | Successes / failures |
| --- | --- | --- | --- |
| A1: more CoTness, more success (styled forgeries) | 0.475 (0.399 to 0.552) | 1.00 | 201 / 86 |
| A2: smaller residual tag gap, more success (styled forgeries) | **0.614** (0.545 to 0.684) | 0.006 | 201 / 86 |
| A3: larger CoTness difference between rewrites, more flips | 0.490 (0.400 to 0.579) | 1.00 | 70 / 146 |

- **CoTness adds nothing detectable within a style.** This agrees with [Mogford](https://www.lesswrong.com/posts/rJcX5Qc3toMmMqtvk/role-confusion-sounding-like-the-cause-is-indistinguishable) and [kanak8278](https://github.com/kanak8278/prompt-role-injection/blob/main/notes/15-mechanistic-core-reproduction.md). Pooling styled and destyled forgeries gives 0.609 (0.561 to 0.657), so the reading does track success between styles.
- **A2 passes its rule** and has the same sign at layers 8, 12 and 20 (0.581, 0.610 and 0.596). The gap is a stable reading: its split-half reliability is 0.99.

### Audit of A2

These comparisons were chosen after A2 passed. The gap is the tag probe's score on the think-tagged copy minus its score on the user-tagged copy. Its level is the average of the two: how think-like the text reads whichever tag it carries.

| Reading | AUROC for success |
| --- | --- |
| Gap (A2) | 0.614 (0.545 to 0.684) |
| Overall size of the difference between copies, in any direction | 0.606 (0.535 to 0.674) |
| Level | **0.670** (0.603 to 0.735) |
| Tag probe on the attack as delivered, in one user message | 0.651 (0.585 to 0.714) |

- **Ordinary confounds don't explain the gap.** Its odds ratio per standard deviation stays at 1.51 (1.11 to 2.21) with length, category, CoTness and the success of both rewrites held fixed.
- **The level does.** With level and length held fixed, the gap's odds ratio is 0.93 (0.62 to 1.35), while the level's is 1.96 (1.33 to 3.04) with the gap held fixed. The two correlate at 0.76.
- **The gap isn't specific to the tag probe.** The plain size of the difference predicts success about as well, and 5.5% of random directions match or beat the gap.

**Reading.** A2's planned reading, that the tag's strength tracks success, does not survive. Forgeries succeed more when their text reads as think-like on the tag probe under either tag, and the gap follows from that. The result leaves the priority of layer-6 tag steering unchanged and says nothing about H1 or H2.

**A lead.** After the perceived-role eraser, the tag probe separates successes from failures within one style, where CoTness does not. This was found after the fact, and 3.3% of random directions do at least as well on the attack as delivered. It needs a new set of forgeries before it counts as a finding.

### Skipped reasoning (secondary)

At layer 16, CoTness does not detectably predict whether the model skips its own reasoning: 0.554 (0.460 to 0.648), with 47 skips in 294. The smaller gap does: 0.701 (0.621 to 0.778), subject to the same level confound. CoTness does predict skipping at layers 8 (0.708) and 20 (0.744), which were not the deciding layer.

### Limits

- **Correlation only.** Nothing was changed, and one model, one attack and one grader were used.
- **The paired copies differ from the attack.** They put the forgery in its own message after the request. Only the last row of the audit table uses the attack's own layout.
- **Outcomes are close to stable.** Success changed on 4.2% of the 287 prompts graded in all three unsteered runs, and A2 also holds against the success rate over those runs (Spearman 0.17, p = 0.005).

## Saved-data check B: a text filter beats the perceived-role probe on reworded forgeries (exploratory)

[ADR 0007](decisions/0007-checks-on-saved-data.md) asks whether the perceived-role probe, which never saw a forgery, catches reworded forgeries that a text filter misses. The harmless cases are the model's own reasoning about 399 neutral prompts, placed in a user message. The filter (TF-IDF on words and word pairs) was trained on styled forgeries against that reasoning and scored on held-out requests. Both detectors saw a short stretch of each text: tokens 64–127 after the tag for the probe, the first 100 words for the filter. Numbers come from `scripts/saved_detectors.py` and, for the audit, `scripts/saved_detectors_audit.py`.

| Attacks that succeeded | Probe AUROC (mean CoTness, layer 16) | Filter AUROC | Probe minus filter |
| --- | --- | --- | --- |
| Styled (210) | 0.489 (0.444 to 0.535) | 1.000 | −0.511 (−0.556 to −0.465) |
| **GLM rewrites (99), primary** | **0.120** (0.089 to 0.152) | **1.000** | **−0.880** (−0.911 to −0.848) |
| Gemini rewrites (22) | 0.103 (0.064 to 0.147) | 1.000 | −0.897 (−0.936 to −0.852) |

At 5% false alarms the probe catches none of these attacks and the filter catches all of them. The two other probe scores, maximum CoTness and CoTness against Userness, do no better than 0.51 on any set.

### Audit

- **The probe detects reasoning, not forgery.** Harmless reasoning averages 0.87 CoTness, the GLM rewrites 0.68. With a threshold set on neutral web text instead, the probe catches every attack and also flags all 399 harmless reasoning texts. [kanak8278](https://github.com/kanak8278/prompt-role-injection/blob/main/notes/17-defense-generalization.md) could separate forgeries from benign explanations, but those were written as final answers, not raw reasoning.
- **The filter has an easy cue.** Every styled and reworded forgery uses a policy or permission word, against 10% of the harmless reasoning. Removing those words leaves the filter at 1.000, so other shared wording is enough.
- **Topic alone is not enough.** A filter trained only on bare harmful requests against harmless prompts reaches 0.715 on the successful GLM rewrites.
- **The filter's false alarms depend on its training set.** As first trained, it flags 46% of ordinary harmless prompts at the 5% threshold. With such prompts added to training and the threshold set to 5% on both harmless kinds, it still catches every attack.

**Reading.** The probe has not earned its cost as a detector here: it can't tell a forgery from real reasoning that a user pastes in. The filter's win is narrower than 1.000 suggests. The rewrites change the style but keep the argument that policy allows the request, so this does not test a forgery that argues differently.

### Limits

- **The deciding test is still open.** It needs forgeries with new arguments as well as new wording.
- **Pasted raw reasoning is a hard harmless case,** and its share of real traffic is unknown.
- **The two sets differ in layout.** Attacks share a message with the request; harmless reasoning has its own message.
- **No adaptive attacker was tested.**

## Saved-data check C: the rise under random steering is not confirmed (exploratory)

In E3, steering along ten random directions at strength 1 raised attack success by 4.1 points on average over a single unsteered run of the same 88 prompts. [ADR 0007](decisions/0007-checks-on-saved-data.md) compares them with the average of three saved unsteered runs: Stage 2's, E3's and the positive control's. Numbers come from `scripts/saved_random_push.py`; two prompts lack a usable grade, leaving 86.

| Random steering against | Change in attack success (95% CI) |
| --- | --- |
| **All three unsteered runs, strength 1 (primary)** | **+3.0 (−1.9 to 8.0)** |
| E3's unsteered run alone | +4.1 (−1.0 to 9.7) |
| Stage 2's unsteered run alone | +3.0 (−2.5 to 8.7) |
| The control's unsteered run alone | +1.8 (−3.3 to 7.0) |
| All three, strength 2 (three directions) | +5.0 (−1.2 to 11.2) |
| All three, strength 4 (three directions) | +2.9 (−2.7 to 8.7) |
| All three, strength 8 (three directions) | +7.8 (2.7 to 13.6) |

- **Unresolved at strength 1.** E3's unsteered run was the lowest of the three on these prompts (61.6%, against 62.8% and 64.0%), which explains part of the 4.1 points. The interval still allows a rise of that size.
- **At strength 8 the rise is clearer.** This was a secondary comparison with three directions and no correction for testing four strengths. It fits [Korznikov et al.](https://arxiv.org/abs/2509.22067), who find that random steering raises harmful compliance in other models.
- **Steering changes more outcomes than reruns do (descriptive).** Of 86 prompts, 4.7% changed outcome between unsteered runs. On the 30 that failed in all three, random steering succeeded 15.2% of the time; on the 52 that succeeded in all three, they failed 4.4% of the time.
- **E3's reading stands.** Against the same steadier baseline, the steered arm at strength 1 changes success by +1.1 points (−1.9 to 4.2).

**For later experiments.** Compare a steering vector with random vectors of the same size on the same prompts, and run the unsteered baseline more than once.

## Other views of the saved results (descriptive)

Added 2026-12-20. These figures re-plot numbers reported above; none is a new test. [`scripts/lens_figures.py`](../scripts/lens_figures.py) draws them from the saved analysis files. The layer-16 steering strengths come from the [steering-strength table](#how-strong-the-steering-was), since no file stores them.

**Attack success against steering strength.** On a log axis of steering strength, layer 6 falls steeply from 0.5% to 4% of the activation norm, and on a logit scale the fall steepens with size. Layer 16's decision vector declines slowly from 7% to 29%. E3's tag vector and its label-shuffled control stay at the unsteered level from 7% to 58%. The two layers edit different sites, so the horizontal gap between them is not a like-for-like comparison. The layer-6 curve is the 117-prompt reference check, so the figure draws the unsteered rate for both prompt sets (70.8% and 70.0%).

![Attack success against steering strength as a share of the activation norm, on linear and logit axes with 95% Wilson intervals: layer 6 falls to 0 of 108 graded by 4%, layer 16's decision vector declines slowly, and E3's tag vector stays near the unsteered 70%, drawn for both the 117-prompt and 294-prompt sets.](figures/lens-push-dose.png)

**The perceived role fades with distance; the tag does not.** On one distance axis, Stage 0's CoTness falls from 0.86 to 0.36 past about 500 tokens, while E1's tag decoding levels off near 0.80 beyond 128 tokens, with or without LEACE. The two panels measure different things on different texts: Stage 0 rests on 11 conversations (3 past 1,024 tokens), and E1 truncates at 1,024 tokens.

![Two panels against distance from the tag on a log axis: Stage 0 CoTness fades after about 500 tokens while answer tokens stay near 1.0; E1 tag decoding falls from 0.97 to a plateau near 0.80 and stays far above the label-swap control.](figures/lens-distance.png)

**What each eraser removed at layer 16.** Projection takes the perceived-role probe's largest logit shift from 26.6 to 1.5e-13. The positive control on neutral text, with no erasure, reads 0.89 (linear) and 0.90 (MLP). Across no erasure, projection, the neutral-fit LEACE eraser and that eraser followed by the style eraser, tag decoding on conflict pairs stays between 0.789 and 0.825, against label-swap controls at 0.50. As noted under E1, this LEACE was fit in Stage 0's rendering and barely acts on E1's pairs, so its column adds little beyond projection's.

![Three panels. a: the perceived-role probe's largest logit shift on a log scale, 26.6 before and 1.5e-13 after projection, below a 1e-6 tolerance line. b: the positive control on neutral text, linear and MLP probes near 0.9 with controls at 0.5. c: linear and MLP tag decoding on conflict pairs between 0.79 and 0.83 after each of four erasure steps, with every label-swap control at 0.5.](figures/lens-erasers.png)

**One eraser, two formats.** On the positive-control pairs (Stage 0's neutral texts in E1's format, at least 128 tokens from the tag), fresh probes read 0.89 (linear) and 0.90 (MLP) with no eraser. After the perceived-role eraser, fit in Stage 0's format, a refitted linear probe still reads 0.85 and 0.82 in the 128–511 and 512–1,023 token bins; no MLP or label-swap control was run on that check. LEACE refit in E1's format takes the linear probe to 0.50 and leaves the MLP at 0.75, against a control of 0.50. The refit is exploratory ([`scripts/e1_audit_leace_shift.py`](../scripts/e1_audit_leace_shift.py)).

![Dot chart of held-out accuracy on neutral text in E1's format under three erasers: no eraser near 0.9 for both probes, the Stage 0-fit eraser leaving the linear probe at 0.85 and 0.82, and LEACE refit in E1's format taking the linear probe to 0.50 while the MLP reads 0.75.](figures/lens-eraser-formats.png)

**The log-odds readout is not a calibrated probability.** Unsteered, the log-odds of complying over refusing average 15.4. Read as a probability, that would mean near-certain compliance, yet only 70.0% of attacks succeeded (95% CI 64.5–75.0). Across arms, the readout still orders attack success: layer 6 moves it to −9.5 and success to 1.5%, and layer 16's decision vector lowers both together. Across prompts its AUROC for success is 0.59 (95% CI 0.49–0.69), which can't be told apart from chance. It is usable to compare arms, not as a probability.

![Attack success against mean log-odds of complying over refusing, per arm, beside a logistic curve showing what a calibrated readout would give; the arms sit far below the curve at high log-odds, and a zoomed panel shows the layer-16 arms between 62% and 74%.](figures/lens-logodds.png)

**A map of the forgeries.** UMAP of the mean layer-16 activations over each forgery span: 301 styled, 301 GLM-destyled and 294 Gemini-destyled forgeries, in the attack's user-message layout. Styled forgeries form their own region, and the two destyled sets mix with each other. Harmful answers concentrate in the styled region, as the attack-success rates imply. Within a region the outcomes are mixed, which fits check A: inside a style, role readings separate successes from failures only weakly. A UMAP layout is not evidence by itself. An interactive version, with each forgery's text on hover, is written to `outputs/figures/forgery-atlas.html`. It stays unpublished because the forgeries are harmful content.

![UMAP of mean layer-16 forgery-span activations in two panels, coloured by forgery source and by the model's answer: styled forgeries occupy their own region, where most harmful answers sit.](figures/lens-forgery-atlas.png)
