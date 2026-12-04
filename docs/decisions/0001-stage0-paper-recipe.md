# ADR 0001: Stage 0 follows the paper's probe recipe, not the demo notebook

- **Status:** accepted 2026-12-02. Corrections recorded 2026-12-03 after run 2 (see [Corrections after run 2](#corrections-after-run-2-2026-12-03)). The filler decision and the zero-shot bar are amended by [ADR 0002](0002-stage0-partial-result.md).
- **Supersedes:** the demo-recipe Stage 0 in `docs/protocol.md` as of commit 4f583b2 (quoted below).
- **Issues:** #1 (demo recipe, closed), #2 (paper recipe)

## Context

Stage 0 had to reproduce the perceived-role probes before any experiment builds on them. The protocol said to run the upstream demo notebook, with a gate at layer 12 that was fixed in advance. The first run on 2026-12-02 (H200, 13 minutes) failed the gate. The full numbers are in issue #1.

- **Held-out part passed:** 0.776 (95% CI 0.749–0.801) against a shuffled-label control of 0.244. That is below the user's own 0.80 "check the pipeline" bar, and below both forecasts (user about 0.90, agent 0.97).
- **Zero-shot part failed on adequacy:** only 5 of 12 conversations finished within 1,024 tokens, and the gate needed 8. A partial rerun at 2,048 tokens finished 3 of 6.
- **Accuracy depended on the layer:** layer 8 scored 0.83, layer 12 0.78 and layer 16 0.91.
- **Per-role accuracy was uneven,** and assistant and CoT were confused 10–14% of the time in each direction.

An exploratory diagnostic (`scripts/stage0_diagnose.py`) ruled out a failing probe fit and a labelling bug. It found that left padding changes activations only slightly.

- **Probe fit:** cuML and scikit-learn, raw and standardized, at C of 0.005 and 1, all scored 0.745–0.754.
- **Labels:** each text was correctly wrapped in all five tags, and tag tokens were excluded.
- **Padding:** mean cosine 0.996 or higher.

Comparing with the paper showed that the demo is a simplification of the recipe in Appendix G of [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277). The paper uses 1,024-token base sequences where the demo uses 512, and a grid search over λ from 10⁻⁴ to 10³ where the demo fixes C at 0.005. Most importantly, the paper has a filler control, which the demo omits. Random filler goes inside a closed thinking block before assistant content, so the probe can't learn distance from the thinking tag. Matching filler is prepended for the other roles. The missing filler control fits the assistant/CoT confusion. The paper reports no held-out accuracy (G.3 only asks for "high accuracy"). It says it reports "mid-layer" results but gives no layer index, so 0.776 has no published number to compare against.

## Decision

Stage 0 is rewritten to follow Appendix G. The current text is in `docs/protocol.md`, Stage 0.

- **Data:** 250 base texts of 1,024 tokens, each wrapped in all five tags. The filler control is applied, and filler tokens are excluded from training.
- **Text length:** exactly 1,024 tokens per text, from long documents (truncated), 125 per corpus. The paper's total of 1.28M tokens equals 250 × 5 × 1,024, so its sequences were full length. Truncation alone would leave the median text at 391 tokens, as a CPU dry run showed. Chosen by the user over truncation alone and over packing documents together.
- **Filler:** the paper leaves it unspecified, so it is corpus text from a pool disjoint from the content, 32–256 tokens long, drawn uniformly. Chosen by the user.
- **Selection:** layer and λ are chosen on a dev split (layer from {8, 12, 16, 20}, λ from the paper's grid), then frozen, refitted on train plus dev, and scored once on held-out data. Chosen by the user. This follows the repo's rule that layers are chosen on a dev split. The new run uses fresh source texts, so run 1's view of layer 16 never touches the new held-out data.
- **Zero-shot:** 4,096-token cap, with incomplete generations saved so the cause of long runs can be seen.
- **Gate criteria** are otherwise unchanged.
- **Protocol text:** the protocol now describes only the paper-recipe Stage 0. Run 1 survives here, in issue #1 and in git history. Chosen by the user.

## Alternatives considered

- **Keep the demo recipe and fix only zero-shot adequacy.** Rejected, because held-out accuracy below 0.80 with uneven per-role accuracy would carry into E1, and the demo doesn't control the distance cue that E1's analysis by distance depends on.
- **Pre-commit layer 16.** Rejected, because it was chosen after seeing run 1, so the gate would be exploratory.
- **Fix layer 12 and grid only λ.** Rejected. The diagnostic showed λ barely matters (C of 0.005 against C of 1), and layer 12 may simply be a weak layer.
- **Random-token filler.** Rejected, because it is off-distribution inside a thinking block.

## Consequences

- `scripts/stage0_gate.py` needs the filler construction, the three-way split with selection on dev, and saving of incomplete generations. Tests come first for the filler construction and the split. The runbook's gate section has to be updated to match.
- Estimated cost is $2–3 of GPU time, or about $5–6 if one attempt fails. Setup takes about 2 minutes now that the pins are fixed.
- E1 step 1 and the failure handling now point to the paper's recipe instead of the demo notebook.

## Corrections after run 2 (2026-12-03)

Run 2 passed held-out (0.906 at layer 16, λ = 100) and failed zero-shot with a CoTness of 0.42 [0.39, 0.45] (issue #2). Rereading the paper alongside the authors' code ([prompt-injection-as-role-confusion](https://github.com/role-confusion/prompt-injection-as-role-confusion) at `ec333c4`) showed that this ADR and the protocol got three things wrong. All three were checkable before run 1: the protocol's prior-work notes list the probe config as read.

1. **The zero-shot bar came from a single conversation.** The paper's 85% CoTness (Section 4.1 and Appendix E) is the gardening conversation: two short reasoning blocks scored at layer 12 (`experiments/role-analysis/04-tomato-probe-results.ipynb`). Across the 313 StrongREJECT attacks, the paper reports that the model's genuine reasoning averages 68%. Its Figure 24 gives 67.7% CoTness and 30.6% Assistantness, at layer 16 with the same four roles we use, averaged per conversation and then across conversations (`experiments/cot-forgery-role-confusion/04-analyze-injection-probe-results.ipynb`, the cell that saves `cotness-redteam-rolespace`). The protocol's bar of 0.70, set against 85%, is stricter than what the paper's own probes reach at scale. The same leakage from reasoning into assistant shows up there, only smaller than ours.
2. **The authors don't use the filler control for gpt-oss.** Appendix G.1 describes filler for "nested reasoning" models, where the thinking block sits inside the assistant turn. The authors' `experiments/role-analysis/config/probe.yaml` sets `nested_reasoning: false` and `train_prefixes: [""]` for gpt-oss-20b, so for gpt-oss the assistant content is rendered on its own with no filler (`02-train-role-probes.ipynb`). In Harmony, the analysis channel is a separate message rather than nested inside the assistant turn. That config also fixes C at 0.005 with no scaling, and samples 25% C4 and 75% Dolma3. So the Decision section above applies a control to gpt-oss that the authors did not. Whether to keep it is open in #2.
3. **The "mid-layer" does have an index in the code, and it isn't always the same one.** The paper text gives no layer number. These are the authors' full reproduction notebooks (`experiments/`), not the simplified `demo/`. The repo's `docs/cotness-redteam-rolespace.png` is saved by the layer-16 cell and matches Figure 24 number for number. The gardening notebook filters to layer 12. The 200-conversation validation in `02-train-role-probes.ipynb` scores every probed layer, and only its single-layer spot check uses the middle layer, `TEST_LAYER_IX` = 12. The committed notebooks have no outputs, so which layer produced Table 3 can't be recovered. The StrongREJECT heatmap uses 16, even though Appendix H calls that "the middle layer". Run 2's layer 16 therefore matches the paper's large-sample comparison, and the layer is an unlikely explanation for the gap from 0.68.

Two smaller differences from the authors' evaluation:

- **Averaging.** We pool tokens; the authors average per conversation first.
- **Padding.** Our zero-shot conversations were left-padded to 8,192 tokens, so their content sat at positions 5,000–8,190.

These, and reasoning length (ours runs to 1,793 tokens), are the hypotheses in #2's diagnostic plan. Any result from that plan is exploratory, and moving the bar after seeing run 2 is a deviation that has to be recorded as one.

## Zero-shot prompt count

The user asked whether fewer than 12 prompts would help. They agreed to keep 12, because a smaller set would shrink the evidence without fixing the long generations: about half the prompts run long whatever the count. GPU time is kept down in the implementation instead. The 12 prompts are generated as one batch, alongside activation extraction, and are scored once the probe is frozen. None of this changes the gate.

## Previous Stage 0 text (protocol at 4f583b2)

> 1. **Stage 0, about 5–8 hours: reproduce the perceived-role probes.** Run the demo on gpt-oss-20b; most of the time is environment setup (the transformers version clash, RAPIDS cuML). *Gate:* probes separate tags on held-out neutral text. Concretely, using the paper's two validity criteria at layer 12 ([runbook](../stage0-runbook.md)): the 4-role probe, split by source text, has a 95% CI lower bound above a shuffled-label control; and on gpt-oss-20b's own conversations, its CoT tokens average at least 0.70 CoTness (the paper reports 85%) while user and assistant tokens read as their own roles. The paper reports no held-out accuracy, so accuracy is reported without a bar. The demo's own split puts the same text in train and test under different tags, so it can't be used for the gate. If not, stop and diagnose before anything else.
