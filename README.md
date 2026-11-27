# Is the role tag lost, or outweighed?

A BlueDot Technical AI Safety Project Sprint project, advised by Julián Szereszewski.

[Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) show that prompt injection works because models infer who is speaking from how text *sounds*, not from its role tag. This project asks what happens to the tag underneath: on gpt-oss-20b, when tag and style conflict, is tag information still decodable once the paper's perceived-role directions are removed, and can that signal sway the model's compliance decision? The answer decides whether lighter fixes (fine-tuning, inference-time steering) can work, or whether the fix has to be architectural.

**Status:** protocol drafted and prior credences recorded; nothing run yet. Stage 0 scripts are ready and waiting on a rented H100. The cost pilot script is written but hasn't run, because the OpenRouter account has no credits yet.

## Documents

| Doc | For | What's in it |
| --- | --- | --- |
| [docs/faq.md](docs/faq.md) | People getting up to speed | Dependency-ordered walkthrough: the paper, vocabulary, hypotheses, experiments, traps, cost, and likely supervisor questions. Start here. |
| [docs/protocol.md](docs/protocol.md) | Everyone | The full research protocol: scientific case, related work, design checks, run instructions, 30-hour plan, risks. Source of truth. |
| [docs/credences.md](docs/credences.md) | The researcher | Prior H0/H1/H2 credences (frozen), forecasts to make before each stage, and an update log. |
| [docs/stage0-runbook.md](docs/stage0-runbook.md) | Whoever runs Stage 0 | Steps to reproduce the perceived-role probes on a rented H100, with the gate set in advance. Uses [scripts/stage0_setup.sh](scripts/stage0_setup.sh) and [scripts/stage0_gate.py](scripts/stage0_gate.py). |
| [scripts/pilot_costs.py](scripts/pilot_costs.py) | Whoever runs Stage 2 | Runs a few StrongREJECT prompts through the forgery pipeline and logs OpenRouter's real token counts and cost per call, to replace the FAQ's guessed costs. Usage is in its docstring. |
| [AGENTS.md](AGENTS.md) | AI coding agents | Hard rules and gotchas for running the experiments. `CLAUDE.md` links to it. |

The protocol and FAQ are copies of live Claude Docs, which may be newer: [protocol](https://claude.ai/artifact/62FmbmGSGc5YkVBfSjYunt), [FAQ](https://claude.ai/artifact/Y8NsRGdCBttRkV35TLYJi5).

## Plan in brief

1. **Stage 0:** reproduce the paper's perceived-role probes with its [demo notebook](https://role-confusion.github.io).
2. **E1:** project the perceived-role directions out of matched tag-swap pairs and probe what's left (linear + MLP, with controls).
3. **Attack data:** generate and grade the CoT Forgery attacks, checking unsteered success against the paper's.
4. **E3 (second priority):** steer along the tag-only signal to separate "present but unused" (H1) from "used but outweighed" (H2).
5. **E2 (optional):** test whether the leftover tag signal predicts attack success, within each style condition, on the same attacks.
