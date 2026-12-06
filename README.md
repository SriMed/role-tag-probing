# Is the role tag lost, or outweighed?

An interpretability study of prompt injection on gpt-oss-20b, advised by Julián Szereszewski.

## Quick hits

- **Question.** [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) show that models decide who is speaking from how text *sounds*, not from its role tag, and that this is why prompt injection works. This project asks whether the tag is still represented once the style-driven signal is removed, and whether boosting it changes the model's decision to comply.
- **Why it matters.** If the tag survives but is outweighed, lighter fixes such as steering or fine-tuning could restore it. If it's lost, the fix has to be architectural.
- **Stage 0 cleared in run 3.**
  - **Held-out text:** the reproduced probes separate role tags at 0.874 accuracy (95% CI 0.843–0.901), against a shuffled-label control with a 95% CI upper bound of 0.271. These are the no-filler probes at layer 16 that the next experiment uses.
  - **The model's own conversations:** the first reproduction read the model's reasoning as only 0.42 CoT and failed its preset bar. A diagnostic chosen after that failure rescored the same 11 conversations under the authors' setup and got 0.69 (95% CI 0.60–0.79), against the paper's 0.68.
  - **Evidence scope:** the probe trained on neutral text and scored the 11 chats zero-shot. The follow-up used the same chats after the original threshold miss, so agreement with the paper is exploratory ([ADR 0002](docs/decisions/0002-stage0-partial-result.md)).
- **How it's run.**
  - Every stage has a pass/fail gate set before it runs.
  - Forecasts are recorded beforehand and scored afterwards.
  - Data is split by source text, and every probe is compared with a random-label control.
  - The evidence-affecting code is test-first.
  - GPU spend so far is about $6 across three runs.
- **Catching my own mistakes.** Checking run 2 against the authors' code showed that our zero-shot bar came from a single-example figure, and that we had added a control the authors don't use for gpt-oss. Both are recorded as [corrections](docs/decisions/0001-stage0-paper-recipe.md#corrections-after-run-2-2026-12-03), and rentals are now blocked until each borrowed value is checked.

## Where to look

- [Protocol](docs/protocol.md): hypotheses, experiments, gates and risks. It is the source of truth.
- [FAQ](docs/faq.md): the same material explained from scratch.
- [Results](docs/results.md): every measured result so far, with confidence intervals, evidence scope and the script behind each number.
- Decision records: [ADR 0001](docs/decisions/0001-stage0-paper-recipe.md) covers how the reproduction recipe changed after each run. [ADR 0002](docs/decisions/0002-stage0-partial-result.md) covers why run 3 cleared Stage 0 and which probes the next experiment uses. [ADR 0003](docs/decisions/0003-e1-specification.md) specifies E1: the conflict pairs, layers, distance cutoff and controls, with every value in [`configs/e1.yaml`](configs/e1.yaml).
- [Gate script](scripts/stage0_gate.py) and its [tests](tests/test_stage0_gate.py): probe training, splits, controls and the pass/fail rule.
- [Credences](docs/credences.md): forecasts made before each run, next to the outcomes.

**Status (2026-12-06).** Run 3 cleared Stage 0, the probe reproduction. E1, the core experiment, erases the probes' directions and tests whether the role tag can still be decoded. Its conflict set (399 matched pairs) is built, and its positive control passes for both probe kinds. Its residual probes haven't run yet: the decisive check's code test stopped the run on a float32 tolerance ([results](docs/results.md#e1-conflict-set-and-positive-control-residual-probes-not-yet-run)). To rerun Stage 0, follow the [runbook](docs/stage0-runbook.md).
