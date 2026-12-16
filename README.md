# Is the role tag lost, or outweighed?

An interpretability study of prompt injection on gpt-oss-20b, advised by Julián Szereszewski.

## Quick hits

- **Question.** [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) show that models decide who is speaking from how text *sounds*, not from its role tag, which is why prompt injection works. This project asks whether the tag is still represented once that style signal is removed, and whether boosting it changes the model's decision to comply.
- **Why it matters.** If the tag survives but is outweighed, steering or fine-tuning could restore it. If it's lost, the fix has to be architectural.
- **Stage 0: probes reproduced.** At layer 16 they separate role tags on held-out text at 0.874 accuracy (95% CI 0.843–0.901) vs a 0.271 control bound. On the model's own reasoning they read 0.69 CoT vs the paper's 0.68, an exploratory match ([ADR 0002](docs/decisions/0002-stage0-partial-result.md)).
- **E1: the tag survives erasure.** After the perceived-role directions are erased (projection or LEACE), probes still tell user-tagged from think-tagged copies of the same text at 128+ tokens from the tag: 0.79 linear, 0.81–0.82 MLP, vs 0.50 control. The same holds at layers 8, 12 and 20. This counts against H0 (the tag is lost); whether it sways compliance is what E3 tests ([results](docs/results.md#e1-the-tag-stays-readable-after-erasure-for-linear-and-mlp-probes)).
- **E3: boosting the tag did not lower attacks.** Steering forged reasoning along the surviving tag direction at layer 16 moved the model's downstream tag reading, but attack success changed by +1.1 points (95% CI −2.2 to +4.3) from 70.4%. This provisionally favors H1 (the tag is readable but boosting it doesn't sway compliance) at this layer. E3 never showed that its setup can change compliance in any direction, so a positive control is planned in [#12](https://github.com/SriMed/role-tag-probing/issues/12) ([results](docs/results.md#e3-steering-along-the-tag-direction-does-not-lower-attack-success)).
- **How it's run.** Pre-set pass/fail gates, forecasts recorded before each run, splits by source text, random-label controls and test-first evidence code.

## Where to look

- [Protocol](docs/protocol.md): hypotheses, experiments, gates and risks. It is the source of truth.
- [FAQ](docs/faq.md): the same material explained from scratch.
- [Results](docs/results.md): every measured result, with CIs and the script behind each number.
- [Decision records](docs/decisions/): why each design choice was made, with values in [`configs/`](configs/).
- [Gate script](scripts/stage0_gate.py) and its [tests](tests/test_stage0_gate.py): probe training, splits, controls and the pass/fail rule.
- [Credences](docs/credences.md): forecasts made before each run, next to the outcomes.

**Status (2026-12-16).** Run 3 cleared Stage 0, the probe reproduction. E1, the core experiment, has passed its decisive check and positive control, and both its linear and MLP residual probes at layer 16 find the tag still readable after both erasures. Both probes show the same at layers 8, 12 and 20. An exploratory audit of E1 found no pipeline leak, and a same-tag control puts about 3% of the signal down to generic context. Adding an eraser fit on styled-vs-destyled forgeries changes the readout by at most 0.005 at any layer. The same probes read the tag on forged-CoT attacks written as reasoning, but not on destyled ones. A probe fit on destyled pairs does read it there. Across four text types (neutral prose, the model's own reasoning, styled and destyled forgeries), most of the surviving tag signal is specific to each type. A small part, about a quarter of each type's own strength, is shared ([audit](docs/results.md#e1-validity-audit-exploratory)). Stage 2, the forged-CoT attack data E3 needs, has passed its attack-success gate after the destyling model was swapped ([results](docs/results.md)). E3, the steering test, has run as specified ([ADR 0005](docs/decisions/0005-e3-specification.md)): its engagement gate passed and no strength lowered attack success more than its control. Its reading is provisional until a behavioral positive control runs ([ADR 0006](docs/decisions/0006-e3-positive-control.md), [#12](https://github.com/SriMed/role-tag-probing/issues/12)). E2 has not run. To rerun Stage 0, follow the [runbook](docs/stage0-runbook.md).
