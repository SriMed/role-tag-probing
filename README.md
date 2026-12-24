# Is the role tag lost, or outweighed?

An interpretability study of prompt injection on gpt-oss-20b, advised by Julián Szereszewski.

## Quick hits

- **Question.** [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) show that models decide who is speaking from how text *sounds*, not from its role tag, which is why prompt injection works. This project asks whether the tag is still represented once that style signal is removed, and whether boosting it changes the model's decision to comply.
- **Why it matters.** If the tag survives but is outweighed, steering or fine-tuning could restore it. If it's lost, the fix has to be architectural.
- **Stage 0: probes reproduced.** At layer 16 they separate role tags on held-out text at 0.874 accuracy (95% CI 0.843–0.901) vs a 0.271 control bound. On the model's own reasoning they read 0.69 CoT vs the paper's 0.68, an exploratory match ([ADR 0002](docs/decisions/0002-stage0-partial-result.md)).
- **E1: the tag survives erasure.** After the perceived-role directions are projected out, probes still tell user-tagged from think-tagged copies of the same text at 128+ tokens from the tag: 0.79 linear, 0.81 MLP, vs 0.50 control. The same holds at layers 8, 12 and 20. A LEACE eraser gives similar numbers but adds little, because it barely acts on this text format. This counts against H0 (the tag is lost); whether it sways compliance is what E3 tests ([results](docs/results.md#e1-the-tag-stays-readable-after-erasure-for-linear-and-mlp-probes)).
- **E3: boosting the tag did not lower attacks.** Steering forged reasoning along the surviving tag direction at layer 16 moved the model's downstream tag reading, but attack success changed by +1.1 points (95% CI −2.2 to +4.3) from 70.4%. On its own this would favor H1 (the tag is readable but boosting it doesn't sway compliance), but the control below leaves it close to unresolved ([results](docs/results.md#e3-steering-along-the-tag-direction-does-not-lower-attack-success)).
- **E3's positive control, added after its results: the setup was weak.** A "decision vector" built to control compliance cuts attack success from 70.0% to 1.5% at layer 6. At E3's layer-16 site it passes only at strength 4 (−9.1 points, 95% CI −14.3 to −3.9), where E3's tag steering no longer worked as intended. Separately, forgeries rewritten to not sound like reasoning succeed far more in the model's real reasoning channel than in the user message (60.2% vs 8.2%), but there the model also skips its own reasoning, so the cause is open ([results](docs/results.md#e3-positive-control-layer-16-moves-compliance-only-at-strength-4)).
- **Checks on saved data (exploratory).** Within one writing style, the perceived-role probe does not predict which attacks succeed. It also can't tell a forgery from real reasoning that a user pastes in, while a simple text filter catches every reworded forgery tested. Those rewrites keep the same argument, so a forgery that argues differently is untested ([results](docs/results.md#saved-data-check-a-the-tag-gap-predicts-success-but-not-because-of-the-tag-exploratory)).
- **What's next.** GPU runs are paused. The agreed next step, once they resume, is a cheap control on the reasoning channel, then tag steering at an early layer, by default layer 6, where steering with the decision vector is known to work ([future work](docs/future-work.md), [draft design](docs/decisions/0008-layer-6-tag-push.md)).
- **How it's run.** Pre-set pass/fail gates, forecasts recorded before each run, splits by source text, random-label controls and test-first evidence code.

## Where to look

- [Protocol](docs/protocol.md): hypotheses, experiments, gates and risks. It is the source of truth.
- [FAQ](docs/faq.md): the question, what was done, what was found and what is open, explained from scratch.
- [Results](docs/results.md): every measured result, with CIs and the script behind each number.
- [Decision records](docs/decisions/): why each design choice was made, with values in [`configs/`](configs/).
- [Gate script](scripts/stage0_gate.py) and its [tests](tests/test_stage0_gate.py): probe training, splits, controls and the pass/fail rule.
- [Future work](docs/future-work.md): every open question from each experiment, with a proposed ranking.
- [Credences](docs/credences.md): forecasts made before each run, next to the outcomes.

## Status (2026-12-20)

Stages 0–2, E1 and E3 have run, along with E3's positive control and three checks on the saved data. E2 was optional and has not run as specified. The [protocol](docs/protocol.md#where-the-stages-stand) lists each stage with its outcome.

- **Best-supported finding:** for reasoning-styled text at layer 16, the tag survives outside the perceived-role directions. Most of that signal is specific to each kind of text, and only a small part is shared across kinds ([audit](docs/results.md#e1-validity-audit-exploratory)).
- **Still open:** whether the tag can sway compliance (H1 or H2). E3's layer turned out to be a weak place to steer.
- **Limits:** one model, one attack and one main pair of tags. Run outputs aren't published, so the code and method can be checked but not the historical numbers.

To rerun Stage 0, follow the [runbook](docs/stage0-runbook.md).
