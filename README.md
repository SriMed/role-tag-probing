# Is the role tag lost, or outweighed?

An interpretability study of prompt injection on gpt-oss-20b, advised by Julián Szereszewski.

## Quick hits

- **Question.** [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) show that models decide who is speaking from how text *sounds*, not from its role tag, and that this is why prompt injection works. This project asks whether the tag is still represented once the style-driven signal is removed, and whether boosting it changes the model's decision to comply.
- **Why it matters.** If the tag survives but is outweighed, lighter fixes such as steering or fine-tuning could restore it. If it's lost, the fix has to be architectural.
- **Stage 0 cleared in run 3.**
  - **Held-out text:** the reproduced probes separate role tags at 0.874 accuracy (95% CI 0.843–0.901), against a shuffled-label control with a 95% CI upper bound of 0.271. These are the no-filler probes at layer 16 that the next experiment uses.
  - **The model's own conversations:** the first reproduction read the model's reasoning as only 0.42 CoT and failed its preset bar. A diagnostic chosen after that failure rescored the same 11 conversations under the authors' setup and got 0.69 (95% CI 0.60–0.79), against the paper's 0.68.
  - **Evidence scope:** the probe trained on neutral text and scored the 11 chats zero-shot. The follow-up used the same chats after the original threshold miss, so agreement with the paper is exploratory ([ADR 0002](docs/decisions/0002-stage0-partial-result.md)).
- **E1: the tag survives erasure at layer 16, for linear and MLP readers.**
  - **What was erased:** the perceived-role probe's directions, removed by projection and, separately, by LEACE fit on neutral text.
  - **Pairs:** the same model-written reasoning, tagged once as user and once as think.
  - **Result:** a refitted linear probe still tells the two tags apart at least 128 tokens from the tag, at 0.79 accuracy after either erasure (95% CI about 0.76–0.82), against a label-swap control at 0.50. A small MLP probe reaches 0.81–0.82. Giving both copies the same positions lowers either probe by only 0.02–0.03.
  - **Scope:** this counts against H0 (the tag is lost) at the frozen layer. It says nothing about whether the tag sways compliance, which is E3's question. Layers 8, 12 and 20 show the same pattern for both probes, and erasure lowers decoding by at most 0.03 beyond distance 128 ([results](docs/results.md#e1-the-tag-stays-readable-after-erasure-for-linear-and-mlp-probes)).
- **How it's run.**
  - Every stage has a pass/fail gate set before it runs.
  - Forecasts are recorded beforehand and scored afterwards.
  - Data is split by source text, and every probe is compared with a random-label control.
  - The evidence-affecting code is test-first.
  - GPU spend so far is about $12: about $6 for Stage 0's three runs and about $6 for E1.
- **Catching my own mistakes.** Checking run 2 against the authors' code showed that our zero-shot bar came from a single-example figure, and that we had added a control the authors don't use for gpt-oss. Both are recorded as [corrections](docs/decisions/0001-stage0-paper-recipe.md#corrections-after-run-2-2026-12-03), and rentals are now blocked until each borrowed value is checked.

## Where to look

- [Protocol](docs/protocol.md): hypotheses, experiments, gates and risks. It is the source of truth.
- [FAQ](docs/faq.md): the same material explained from scratch.
- [Results](docs/results.md): every measured result so far, with confidence intervals, evidence scope and the script behind each number.
- Decision records: [ADR 0001](docs/decisions/0001-stage0-paper-recipe.md) covers how the reproduction recipe changed after each run. [ADR 0002](docs/decisions/0002-stage0-partial-result.md) covers why run 3 cleared Stage 0 and which probes the next experiment uses. [ADR 0003](docs/decisions/0003-e1-specification.md) specifies E1: the conflict pairs, layers, distance cutoff and controls, with every value in [`configs/e1.yaml`](configs/e1.yaml).
- [Gate script](scripts/stage0_gate.py) and its [tests](tests/test_stage0_gate.py): probe training, splits, controls and the pass/fail rule.
- [Credences](docs/credences.md): forecasts made before each run, next to the outcomes.

**Status (2026-12-07).** Run 3 cleared Stage 0, the probe reproduction. E1, the core experiment, has passed its decisive check and positive control, and both its linear and MLP residual probes at layer 16 find the tag still readable after both erasures. Both probes show the same at layers 8, 12 and 20. A first audit of E1 found no pipeline leak; a same-tag negative control and erasure fit on conflict-style data are still to run. E2 and E3 have not run. To rerun Stage 0, follow the [runbook](docs/stage0-runbook.md).
