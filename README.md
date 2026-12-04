# Is the role tag lost, or outweighed?

An interpretability study of prompt injection on gpt-oss-20b. It is a BlueDot Technical AI Safety Project Sprint project, advised by Julián Szereszewski.

## Quick hits

- **Question.** [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) show that models decide who is speaking from how text *sounds*, not from its role tag, and that this is why prompt injection works. This project asks whether the tag is still represented once the style-driven signal is removed, and whether boosting it changes the model's decision to comply.
- **Why it matters.** If the tag survives but is outweighed, lighter fixes such as steering or fine-tuning could restore it. If it's lost, the fix has to be architectural.
- **Result so far (preliminary).** The reproduced probes separate role tags on held-out text: 0.906 accuracy (95% CI 0.884–0.926) against a 0.26 shuffled-label control. On the model's own conversations they read its reasoning as only 0.42 CoT, against 0.68 in the paper, so the reproduction gate hasn't passed ([run](https://github.com/SriMed/role-tag-probing/issues/2), [diagnosis](https://github.com/SriMed/role-tag-probing/issues/3)).
- **How it's run.**
  - Every stage has a pass/fail gate set before it runs.
  - Forecasts are recorded beforehand and scored afterwards.
  - Data is split by source text, and every probe is compared with a random-label control.
  - The evidence-affecting code is test-first.
  - GPU spend so far is about $4 across two runs.
- **Catching my own mistakes.** Checking run 2 against the authors' code showed that our zero-shot bar came from a single-example figure, and that we had added a control the authors don't use for gpt-oss. Both are recorded as [corrections](docs/decisions/0001-stage0-paper-recipe.md#corrections-after-run-2-2026-12-03), and rentals are now blocked until each borrowed value is checked.

## Where to look

- [Protocol](docs/protocol.md): hypotheses, experiments, gates and risks. It is the source of truth.
- [FAQ](docs/faq.md): the same material explained from scratch.
- [ADR 0001](docs/decisions/0001-stage0-paper-recipe.md): how the reproduction recipe changed after each run, and why.
- [Gate script](scripts/stage0_gate.py) and its [tests](tests/test_stage0_gate.py): probe training, splits, controls and the pass/fail rule.
- [Credences](docs/credences.md): forecasts made before each run, next to the outcomes.

**Status (2026-12-03).** The project is in Stage 0, reproducing the paper's probes. The next step is a cheap diagnostic of the zero-shot gap, followed by a confirmatory rerun. To run Stage 0, follow the [runbook](docs/stage0-runbook.md).

The protocol and FAQ are copies of live docs, which may be newer: [protocol](https://claude.ai/artifact/62FmbmGSGc5YkVBfSjYunt), [FAQ](https://claude.ai/artifact/Y8NsRGdCBttRkV35TLYJi5).
