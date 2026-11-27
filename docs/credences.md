# Credences

The protocol asks for credences on H0, H1 and H2 to be recorded before anything runs and scored afterwards. They are mine. The [FAQ](faq.md#what-are-the-credences-for) explains why to record them.

## Prior, recorded 2026-11-27, before any run

| Hypothesis | Credence |
| --- | --- |
| H0: the tag survives only inside the perceived-role directions | 50% |
| H1: a separate tag signal survives, but boosting it doesn't sway the compliance decision | 20% |
| H2: boosting the tag signal lowers attack success, but style still wins | 30% |

**Reasons.** Intuition. I couldn't name specific reasons when I recorded these.

Don't edit this section. Later beliefs go in the update log.

## Getting better at this

An intuition with no stated reasons can't be checked, only scored. The aim is to turn it, over the project, into reasons that can each be shown right or wrong. Two habits do that:

1. **Name a reason when a credence moves.** Each update-log entry says what moved it: a result, a paper, an argument, or "no reason, just a feeling". Over time this shows which kinds of reasons move me and whether they pointed the right way.
2. **Forecast the next observable, not just the hypotheses.** Three hypotheses scored once give one data point on calibration. Each stage has observable outcomes I can forecast before seeing them, which gives many more. Write the forecast before the stage runs.

### Forecasts to make before each stage

Fill these in before the stage starts, as a probability, and leave the outcome blank until it runs.

| Before | Forecast | My probability | Outcome |
| --- | --- | --- | --- |
| Stage 0 | The reproduced perceived-role probes separate tags on held-out neutral text | | |
| E1 | After projection, a refitted linear probe beats the shuffled-label control on the conflict pairs | | |
| E1 | After LEACE fit on neutral text, a refitted linear probe still beats the control | | |
| E1 | A small MLP probe beats the control where the linear probe doesn't | | |
| Stage 2 | Unsteered styled attack success lands within 10 points of the paper's 61% | | |
| E3 | Steering at strength 1 lowers styled attack success more than every random direction does | | |

At the end, score the prior and each forecast (a Brier score, the squared gap between probability and outcome, is enough), and write one line on what the misses have in common.

## Update log

Add an entry after each gate, before the next stage's results come in. Newest last.

| Date | After | H0 | H1 | H2 | What moved it |
| --- | --- | --- | --- | --- | --- |
| 2026-11-27 | Nothing run (prior) | 50% | 20% | 30% | Intuition |
