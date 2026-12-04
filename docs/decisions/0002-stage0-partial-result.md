# ADR 0002: Close Stage 0 as a partial result and carry no-filler layer-16 probes into E1

- **Status:** accepted 2026-12-03.
- **Amends:** [ADR 0001](0001-stage0-paper-recipe.md) (the filler control and the zero-shot bar) and the protocol's stopping rule for Stage 0.
- **Issues:** #2 (paper recipe, run 2), #3 (zero-shot diagnostic, run 3)

## Context

Run 2 followed the paper's recipe as ADR 0001 read it. Held-out passed: 0.906 (95% CI 0.884–0.926) at layer 16, against a shuffled-label control of 0.26. The zero-shot part failed. CoTness was 0.42 pooled, against a bar of 0.70, and the CoT tokens split evenly between CoT and assistant.

Rereading the paper alongside the authors' code showed three problems with that setup (ADR 0001, "Corrections after run 2"):

- The 0.70 bar was set against a single example. The paper's large-sample figure is 68% at layer 16, averaged per conversation.
- The authors don't use the filler control for gpt-oss.
- Our zero-shot conversations were heavily left-padded.

The exploratory diagnostic in #3 rescored run 2's own 11 conversations and varied one factor at a time. It reproduced run 2 exactly, at held-out 0.9060. Before the run, the user decided that this would be the last Stage 0 run and that E1 would follow whatever the outcome.

## Findings (run 3, exploratory)

**Evidence boundary.** Run outputs (activations, probes, per-token scores) are not published; `outputs/` is gitignored. The numbers below come from the summary file of `scripts/stage0_diagnose_zs.py`. Rerunning that script reproduces them, but only from run 2's saved conversations and folds, which are also unpublished. A reader can check the code and the method, not the historical numbers.

- **Under the authors' setup, our conversations match the paper.** With no filler, per-conversation averaging, no padding and layer 16, CoTness is 0.693 (95% CI 0.598–0.785, bootstrap over conversations). The paper's 0.68 is inside that interval. The authors' own gardening conversation scores 0.883 at layer 16, against the paper's 85%.
- **The filler control was the main cause of run 2's failure.** At layer 16, CoTness per conversation is 0.46 with filler and 0.69 without.
- **Averaging matters a little and padding not at all.** Per-conversation averaging adds 0.05–0.08 over pooling, and padding changes CoTness by 0.01 at most.
- **The layer matters a lot, in different ways for the two recipes.**
  - Filler probes peak at layers 8 and 12, at about 0.70.
  - No-filler probes peak at layers 8 and 16, and reach only 0.47 at layer 12. There they read 65% of CoT tokens as assistant, with held-out accuracy 0.72.
  - We can't compare our layer 12 with the authors'. Their probes used a different corpus mix (25/75 C4/Dolma3) and C (5e-3).
- **Held-out accuracy is lower without filler** but still passes: 0.874 (0.843–0.901) at layer 16, against a control upper bound of 0.271.

Full tables are in #3.

## Decision

1. **Stage 0 closes as a partial result.**
   - The held-out criterion passed under a frozen plan.
   - The zero-shot criterion failed its preregistered bar.
   - In an exploratory analysis chosen after that failure, it matched the paper's large-sample figure.
   - No fresh confirmatory run is done.

   This deviates from the protocol's stopping rule, which would hold E1 until a gate passes. The user accepted the deviation before run 3, deciding it would be the last Stage 0 run. Every E1 result carries this caveat.
2. **E1 uses the no-filler probes at layer 16, with C = 0.01, refit on train plus dev** (`outputs/stage0-diag/probes_e1_layer.pkl`).
   - The rule was fixed before run 3: no-filler by default; filler only if no-filler's held-out CI lower bound wasn't above the control's upper bound. CoTness results were not allowed to change the choice.
   - No-filler passed, so the filler fallback didn't trigger. This matches the authors' gpt-oss config.
   - C stays at our dev-selected 0.01 rather than the authors' 5e-3, because the run-1 diagnostic found C barely matters.
3. **E1's perceived-role layer is frozen at 16.** It was chosen before run 3. It also has the run's highest no-filler held-out accuracy, and it is the layer of the paper's large-sample figure. Residual probes in E1 may still be read per layer, as the protocol says, but projection and the decisive check use the layer-16 perceived-role probe.

## Alternatives considered

- **A fresh confirmatory run with new texts and prompts**, the action the #3 decision rule pointed to. Not done, because the user decided before run 3 to move on to E1. It would cost about $2 and an hour.
- **Keep the filler probes.** Rejected. They fail zero-shot at layer 16, the authors don't use filler for gpt-oss, and the rule fixed before the run chose no-filler.
- **Switch to layer 8,** where no-filler zero-shot CoTness is highest (0.765). Rejected. That would be a post-hoc choice on the same 11 conversations, and layer 8's held-out accuracy is lower (0.786).

## Consequences

- E1 write-ups state that the perceived-role probes passed held-out under a frozen plan, and matched the paper's zero-shot figure only in an exploratory analysis.
- E1 step 1 loads the saved probes instead of retraining.
- The protocol's Stage 0 entry and next step change to match. Its stopping rule is unchanged; this ADR records the one exception.
