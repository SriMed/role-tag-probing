# Results so far

This page collects every measured result, from first runs to the latest, with what each one does and does not establish. It covers Stage 0 (reproducing the perceived-role probes), one exploratory follow-up, and E1's checks so far. No residual-probe result exists yet, and E2–E3 have not run. The [protocol](protocol.md) defines the stages, gates and hypotheses, and the [decision records](decisions/) explain the choices made between runs.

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

## E1: conflict set and positive control (residual probes not yet run)

As of 2026-12-06, E1 has run as far as its decisive check, under the choices frozen in [ADR 0003](decisions/0003-e1-specification.md) and [`configs/e1.yaml`](../configs/e1.yaml). The commands are `generate`, `neutral`, `extract` and `analyze --blocks posctrl` in [`scripts/e1_run.py`](../scripts/e1_run.py), run on one H100 NVL.

- **Conflict set.** gpt-oss-20b generated reasoning for 600 drawn OASST1 prompts. 399 analyses (66.5%) were eligible: 111 hit the 4,096-token cap without finishing, and 90 were under 128 tokens. That gives 399 matched user/think pairs (target 400, floor 250) and 373,224 token rows per layer.
- **Perceived-role probes per layer.** The rebuilt neutral texts match Stage 0's digest. The layer-16 probe reproduces its held-out accuracy of 0.874. The probes refit with the same recipe for the descriptive layers reach 0.786 (layer 8), 0.722 (layer 12) and 0.826 (layer 20) held out.
- **Positive control: passes.** On Stage 0's neutral texts rendered as user/think pairs, at layer 16 and at least 128 tokens from the tag, with no erasure, a probe tells the two copies apart on 50 held-out sources:

  | Probe | Accuracy [95% CI] | Label-swap control [95% CI] |
  | --- | --- | --- |
  | Linear | 0.890 [0.865, 0.912] | 0.515 [0.498, 0.531] |
  | MLP | 0.900 [0.875, 0.922] | 0.499 [0.484, 0.513] |

  So the method can detect a tag-only difference far from the tag when style doesn't conflict. Its level, about 0.89, gives no anchor for the conflict pairs.
- **Decisive check: not yet passed as implemented.** Projection reduces the perceived-role probe's largest logit shift on held-out conflict rows from 26.6 to 1.5e-13 in float64, and the probe then predicts its top intercept (chance) on every row. The pipeline's code check measures float32 copies of the projected activations instead. There the float32 rounding left 1.12e-06, above its 1e-6 tolerance, so analysis stopped before any residual probe was fit. Until the check is corrected, E1 has no residual-probe result and nothing bears on H0, H1 or H2.

Forecasts for E1–E3 are recorded in advance in [credences](credences.md).
