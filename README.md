# Is the role tag lost, or outweighed?

A BlueDot Technical AI Safety Project Sprint project, advised by Julián Szereszewski.

[Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) show that prompt injection works because models infer who is speaking from how text *sounds*, not from its role tag. This project asks what happens to the tag underneath: on gpt-oss-20b, when tag and style conflict, is tag information still decodable once the paper's perceived-role directions are removed, and can that signal sway the model's compliance decision? The answer decides whether lighter fixes (fine-tuning, inference-time steering) can work, or whether the fix has to be architectural.

**Status (2026-12-03):** Stage 0 has run twice on gpt-oss-20b, and its gate hasn't passed yet. Held-out, the reproduced probes separate tags well: 0.906 accuracy (95% CI 0.884–0.926) against a 0.26 shuffled-label control. On the model's own conversations, though, its reasoning reads as only 0.42 CoT, against 0.68 in the paper's large-sample result ([#2](https://github.com/SriMed/role-tag-probing/issues/2)). A diagnostic of that gap, and the choice of recipe and bar for a confirmatory rerun, are in progress ([#3](https://github.com/SriMed/role-tag-probing/issues/3)). Nothing past Stage 0 has run. The cost pilot script is written but hasn't run, because the OpenRouter account has no credits yet.

## Documents

| Doc | For | What's in it |
| --- | --- | --- |
| [docs/faq.md](docs/faq.md) | People getting up to speed | Dependency-ordered walkthrough: the paper, vocabulary, hypotheses, experiments, traps, cost, and likely supervisor questions. Start here. |
| [docs/protocol.md](docs/protocol.md) | Everyone | The full research protocol: scientific case, related work, design checks, run instructions, 30-hour plan, risks. Source of truth. |
| [docs/credences.md](docs/credences.md) | The researcher | Prior H0/H1/H2 credences (frozen), forecasts to make before each stage, and an update log. |
| [docs/stage0-runbook.md](docs/stage0-runbook.md) | Whoever runs Stage 0 | The pre-rental review and the steps to reproduce the perceived-role probes on a rented Hopper GPU, with the gate set in advance. Uses [scripts/stage0_setup.sh](scripts/stage0_setup.sh), [scripts/stage0_dryrun.py](scripts/stage0_dryrun.py) (CPU check before renting) and [scripts/stage0_gate.py](scripts/stage0_gate.py). |
| [docs/decisions/](docs/decisions/) | Reviewers | Decision records. [ADR 0001](docs/decisions/0001-stage0-paper-recipe.md) explains why Stage 0 moved from the demo notebook to the paper's recipe, and where that recipe was later found to differ from the authors' code. |
| [scripts/stage0_diagnose_zs.py](scripts/stage0_diagnose_zs.py) | Whoever runs the Stage 0 diagnostic | Exploratory check of why zero-shot CoTness falls short of the paper's: padding, averaging, position, the filler control, and layer. |
| [scripts/pilot_costs.py](scripts/pilot_costs.py) | Whoever runs Stage 2 | Runs a few StrongREJECT prompts through the forgery pipeline and logs OpenRouter's real token counts and cost per call, to replace the FAQ's guessed costs. Usage is in its docstring. |

The protocol and FAQ are copies of live Claude Docs, which may be newer: [protocol](https://claude.ai/artifact/62FmbmGSGc5YkVBfSjYunt), [FAQ](https://claude.ai/artifact/Y8NsRGdCBttRkV35TLYJi5).

## Plan in brief

1. **Stage 0:** reproduce the paper's perceived-role probes with the recipe in its Appendix G and the authors' code ([project page](https://role-confusion.github.io)), and check them on held-out text and on the model's own conversations.
2. **E1:** project the perceived-role directions out of matched tag-swap pairs and probe what's left (linear + MLP, with controls).
3. **Attack data:** generate and grade the CoT Forgery attacks, checking unsteered success against the paper's.
4. **E3 (second priority):** steer along the tag-only signal to separate "present but unused" (H1) from "used but outweighed" (H2).
5. **E2 (optional):** test whether the leftover tag signal predicts attack success, within each style condition, on the same attacks.
