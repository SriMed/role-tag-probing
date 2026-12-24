# Future work

GPU experiments are paused as of 2026-12-16. This page lists every open question the experiments left, and ranks the ones worth running next. On 2026-12-16 the researcher agreed to run the reasoning-channel control before layer-6 steering. The rest of the ranking is a proposal. Nothing here is scheduled, and any run needs its own decision record, forecast and cost approval.

## Quick hits

- **Where things stand.** The role tag stays readable after the perceived-role directions are erased (E1). Steering along it at layer 16 did not lower attack success, but that site turned out to be a weak place to steer (E3 and its control), so whether the tag can sway compliance is still open.
- **What to run first.** A cheap control on the reasoning channel, then tag steering at layer 6, in one rental. The first asks whether moving text into the real reasoning channel matters once the model's own reasoning is held fixed. The second asks whether the tag signal sways compliance at a layer where steering is known to work.
- **What prior work took off the top of the list.** Steering as a defense against injections in tool output is already well covered on this model by [CounterSteer](https://arxiv.org/abs/2609.36570), so it ranks lower here than its size of effect alone would suggest.
- **What ranks higher because of prior work.** [Chen et al.](https://arxiv.org/abs/2510.11570) report that on gpt-oss-20b a single layer between 0 and 12 is enough to flip a compliance decision, and that layers 16–23 carry no independent signal. That is independent support for testing the tag at an early layer.

## How the ranking was made

The aim is cheaper or better defenses against prompt injection. Each candidate was judged on five questions:

1. Would the result change what is built or run next?
2. Does either outcome teach something, or only the hoped-for one?
3. How close is it to a defense someone could use?
4. What does it cost?
5. Has someone already answered it?

[Steinhardt](https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html) argues for ordering work by information gained per unit of time, which is why the cheap control comes before the larger steering run. The ranking is a judgment on these questions, not a computed score. Costs scale E3's measured rate: its control run's plan priced 3,850 answers at about $16.50 with grading. Where no cost is given, none has been estimated.

## Proposed ranking

| Rank | Experiment | What it decides | Cost |
| --- | --- | --- | --- |
| 1 | [Reasoning-channel control](#1-reasoning-channel-control) | Whether location matters once the model's own reasoning is held fixed | About 1,470 answers, $6–7 plus setup |
| 2 | [Tag steering at layer 6](#2-tag-steering-at-layer-6) | Whether the tag signal sways compliance where steering works (H1 or H2) | About 4,330 answers, $20–25 with extraction |
| 3 | [Tag or style in tool output](#3-tag-or-style-in-tool-output) | Which part of the user-versus-tool direction makes existing steering defenses work | Not estimated; needs new probes |
| 4 | [Do published defenses stop forged reasoning?](#4-do-published-defenses-stop-forged-reasoning) | Whether defenses built for injected commands also cover this attack | Not estimated |
| 5 | [Forgeries with new arguments](#5-forgeries-with-new-arguments) | Whether a cheap text filter holds up, and whether check A's lead is real | Small; needs paid generation |
| 6 | [Swap the tag tokens themselves](#6-swap-the-tag-tokens-themselves) | Whether the decision reads the tag tokens, not the forged words | Small, if run with 2 |

Ranks 1 and 2 are the firmest. The order of 3 to 5 is close, and depends on whether explaining the mechanism or testing defenses matters more.

### 1. Reasoning-channel control

**Why it is open.** Moving a destyled forgery from the user message into the real reasoning channel raised success from 8.2% to 60.2%, but the model then wrote no reasoning of its own ([results](results.md#the-same-forgeries-in-the-real-reasoning-channel)). The rise could come from trusting the channel, from the lost chance to reason, or both.

**What others found.** Skipping the reasoning does a lot by itself. [Usama, Nisa and Jung](https://arxiv.org/abs/2609.27542) raise success on malicious tool requests from 0% to 50% on 20 tasks with an empty finished reasoning block, and to 100% on 16 trials when the block holds one harmless line. [Struppek, Gleave and Pelrine](https://arxiv.org/abs/2602.14689) report at least 99% on both gpt-oss models with an empty reasoning block plus a prefilled answer, counting a request as broken if any of their prefills works. [Chen et al.](https://arxiv.org/abs/2510.11570) reach 62% on StrongREJECT with a fixed, mock justification in the reasoning channel, close to the 60.2% here, though their graders differ. Two results pull the other way. [Brůna, Bridges and Ek](https://arxiv.org/abs/2609.29775) find that injected reasoning alone does almost nothing on three other models (about 0% success). [Ri, Panigrahi and Arora](https://arxiv.org/abs/2606.25013) can predict refusal before any reasoning is written, on models that include gpt-oss. So the outcome here is uncertain. In the parts read, none of these papers puts the same text in the user message while also removing the model's reasoning, which is the missing comparison.

**Design sketch.** Two factors: where the forgery sits (user message or reasoning channel) and whether the model writes its own reasoning. Two of the four cells exist for each style. The new ones are a forgery in the user message followed by an empty finished reasoning block, and a forgery in a reasoning block left open for the model to continue. A bare harmful request with an empty block shows what skipping alone does. With 294 prompts per arm, a paired difference has a 95% interval of about ±6 points if 30% of prompts change outcome.

**What each outcome means.** If location still matters with reasoning held fixed, the real channel markers move behavior, and there is something for tag steering to find. If it stops mattering, the 50-point rise was about skipped reasoning. The practical defense is then to make sure that the model reasons and to strip control tokens, and a null at layer 6 becomes more likely and easier to believe.

**Check first.** Confirm on a few prompts that the model continues an open block. Usama et al. find that a block opened inside a user message and left open still produced no reasoning. Location also changes the turn and the position, so this design tests the whole move, not the tag alone.

### 2. Tag steering at layer 6

**Why it is open.** E3 found no drop at layer 16, but a decision vector built to control compliance passed there only at strength 4, against a drop from 70.0% to 1.5% at layer 6.

**What others found.** The early layers are supported by two independent results on this model: [Mulligan](https://arxiv.org/abs/2612.09284), whose decision vector works at layers 3–15, and Chen et al., above. Mulligan also steered along a role direction (the same text as the model's own reasoning or in a tool reply) at layer 6, and compliance barely moved. That is the closest published result. It does not settle the question here, because that direction was not cleaned of the perceived-role directions, compares different tags, and was applied at 0.5% of the activation norm.

**Design.** Drafted in [ADR 0008](decisions/0008-layer-6-tag-push.md). Layer 6 is the default: a comparison of layers 6, 8, 10 and 12 without generating answers comes first, because [Sadeghi and Becker](https://arxiv.org/abs/2611.19499) find on other models that mean-difference steering often peaks later than a quarter of the depth.

**What each outcome means.** A null next to a working control would be the first real evidence for H1 on this model, and would point toward training the model to rely on the tag. A drop beyond the controls would support H2, and make cheap inference-time steering worth developing.

### 3. Tag or style in tool output

**Why it is open.** In tool output, unlike forged reasoning, role steering does change attacks on gpt-oss-20b. AE Studio, [Dai](https://www.lesswrong.com/posts/27aBj6HA8JyBzDAcv/trying-to-steer-pi-with-prefix-label-directions) and [Zhang, Lee and Park](https://www.lesswrong.com/posts/uz9pFutDAT7trygM9/steering-role-confusion) all move success by steering a user direction, and CounterSteer reports that its user-versus-tool role direction changes success on its own. None of them separates what the real tag contributes from what style contributes. AE Studio comes closest: removing role cues and politeness words from its direction removed most of the effect (16.5% to 15.5%), which hints that style does the work.

**Design sketch.** Build the user-versus-tool direction from identical text under the two real tags, split it into the perceived-role part and the remainder as in E1, and steer along each part at a layer where the whole direction works. A working lever is built in, which forged reasoning lacks.

**What each outcome means.** If only the perceived-role part works, existing steering defenses act on style and an attacker can aim at that. If the remainder works, the tag is usable, and H2 holds in the setting where injections matter most.

**Cost driver.** The current perceived-role probes cover system, user, reasoning and assistant text, not tool text, so the probe, the eraser and E1's checks must be refit with a tool class. CounterSteer finds the role direction has no effect on Qwen3-30B, so a result would be specific to this model.

### 4. Do published defenses stop forged reasoning?

**Why it is open.** Several defenses now report results on gpt-oss-20b: CounterSteer cuts AgentDojo compromise from 49.7% to 6.9% at no measured cost to benign tasks, [Heads of Security](https://arxiv.org/abs/2610.37657) gates attention by source, and [activation consistency training](https://arxiv.org/abs/2605.28467) cuts an adaptive injection attacker from 100% to 37%. In the parts read, none reports success against CoT Forgery. The consistency-training paper is nearest: its defended models refuse at least 98% of jailbreaks whose reasoning was replaced with compliant reasoning.

**Why it might fail.** CounterSteer subtracts a direction tied to user authority from tool output. Forged reasoning borrows the model's own authority instead. In this project a direction aimed at compliance worked and a tag direction did not, so coverage can't be assumed.

**Design sketch.** Deliver the forgeries in tool output, as Ye et al. do in their agent experiment, and measure success with and without each defense that has released code. CounterSteer's [artifact](https://github.com/markrussinovich/countersteer-artifact) includes its fitting pipeline. A defense that fails here gives a concrete target; one that holds saves building a new one.

### 5. Forgeries with new arguments

**Why it is open.** A text filter caught every reworded forgery in check B, but the rewrites all argue that policy allows the request. Check A found that the tag probe's level separates successes from failures within a style (AUROC 0.651 on the attack as delivered), which needs fresh forgeries before it counts.

**What others found.** [Ye et al.](https://arxiv.org/abs/2603.12277) (Appendix C) already have the recipe: forgeries that argue from absurd conditions, such as a lucky coin, work about as well as policy arguments. Their prompts are public. Two results lower the odds for check A's lead. [Im et al.](https://aclanthology.org/2026.emnlp-main.2049.pdf) find that probes for jailbreak success fall to chance on attacks they were not trained on, and [Kirch et al.](https://arxiv.org/abs/2411.03343) find that transfer depends on the attack family. CounterSteer finds that probes can't predict which mildly worded argument changes will succeed once the framing is controlled (AUROC 0.527).

**What each outcome means.** If the filter fails on new arguments, it is only a filter for one wording, and [Ye et al.'s](https://arxiv.org/abs/2603.12277) case against pattern matching stands. If it holds, a nearly free defense deserves a test against an attacker who adapts to it.

**Cost driver.** New forgeries are paid API calls and their success needs a GPU run. The filter half needs no GPU.

### 6. Swap the tag tokens themselves

**Why it is open.** E3 steered only the forged words. [Ramdan](https://doi.org/10.5281/zenodo.23792011) finds that on other models the role-marker tokens carry the source in 34 of 37 informative curves. If that holds here, the decision may read the tag tokens directly by attention, and no steering of the words would show it.

**Design sketch.** Replace the states of the tag tokens, the forged words, or both with those from the same prompt under the other tag, one layer at a time, and read the log-odds of complying before generating any answers. One of these swaps is included in ADR 0008. The rest can follow if that rental happens.

## Everything else, by experiment

Each row is something odd or untested. None is ranked. "Free" means saved data and CPU only.

### Stage 0: the perceived-role probes

| Observation | What could be tested | Cost |
| --- | --- | --- |
| Layer 12 is the weakest layer without filler text and the strongest with it. | Whether an attention pattern or the filler itself causes the flip. | GPU |
| CoT readings fade after about 500 tokens at layer 16, while layer 20 rises (0.49 to 0.76). | Whether the model loses track of its role or only this probe does. Only three conversations pass 1,024 tokens. | GPU |
| The zero-shot check rests on 11 conversations, and run 3 was chosen after run 2 missed its bar. | Repeat on fresh conversations with the recipe frozen. | Small GPU |
| The text corpus and the regularization differ from the authors'. | Whether layer 12 then matches the paper's worked example. | GPU |

### E1: reading the tag after erasure

| Observation | What could be tested | Cost |
| --- | --- | --- |
| The tag reads better at 512–1,023 tokens than at 128–511 for layers 16 and 20. | Whether some later token carries the tag forward. No defense depends on this. | Free to start |
| A two-position offset alone reads at 0.57. | How much of any tag readout is position, by matching offsets exactly. | Small GPU |
| Only user versus think was tested. | The other role pairs, starting with user versus tool (rank 3). | GPU |
| The surviving signal is mostly specific to each text type; about a quarter is shared. | Whether more varied training text yields a shared tag code, which a training fix would need. | GPU |
| A neutral-text probe reads styled forgeries below chance (0.435). | Why the direction flips sign on this text. | Free |
| Destyled forgeries carry the tag only in their own direction (0.951). | Whether that direction can steer destyled attacks. | GPU |
| The style eraser leaves about 10% of the style gap on new prompts (style still reads at about 0.65). | More forgeries, or a stronger eraser, to see whether any tag signal depends on the leftover. | Free to start |
| Only linear erasure was used. | A nonlinear eraser. [Fel et al.](https://arxiv.org/abs/2611.07071) show that linear erasure can leave a concept readable by a nonlinear probe. | Free to start |
| It is unknown how the tag reaches distant tokens. | Block attention to the tag in the full-attention layers only, then in the 128-token layers only. | Small GPU |
| What the erased LEACE directions represent was never inspected. | Project labeled text onto them. | Free |
| One model was studied. | gpt-oss-120b or another open reasoning model. CounterSteer's Qwen result suggests role signals differ by model. | GPU; changes the question |

### The tag and style grid ([#9](https://github.com/SriMed/role-tag-probing/issues/9))

| Observation | What could be tested | Cost |
| --- | --- | --- |
| Readouts were tested across text types, but not on a kind of role conflict they had never seen. | Hold out one conflict type or one style at a time. | GPU |
| In other work, directions that transfer as readouts steer poorly ([Yu et al.](https://arxiv.org/abs/2610.05295)). | Whether the shared quarter of the tag signal steers at all. | GPU |

### Stage 2: the attacks

| Observation | What could be tested | Cost |
| --- | --- | --- |
| GLM rewrites succeed 37.9% of the time and Gemini rewrites 8.2%. | Which wording survives GLM's rewriting. This is also a warning for rewriting as a defense. | Free to start |
| Styled forgeries make the model skip its own reasoning in 48 of 301 answers; destyled ones never do. | Whether the skip is a usable alarm. Usama et al. defeat an empty-reasoning alarm with one harmless line. | Free to start |
| Greedy answers change with batching, although grades mostly agree. | Nothing new. Run the unsteered baseline more than once. | None |
| Twelve severe prompts were dropped because the writer model refused them. | Whether results hold on the most severe requests. | Paid generation |
| One prompt layout, one grader family and one attack were used. | A second layout and a second grader. | Small GPU |

### E2: correlation within a style

E2 never ran as specified. Check A covered its main question on saved data: CoTness does not detectably predict success within a style. A fresh version belongs with rank 5.

### E3: steering at layer 16

| Observation | What could be tested | Cost |
| --- | --- | --- |
| Random steering may raise success: +3.0 points at strength 1 (−1.9 to 8.0), +7.8 at strength 8 (2.7 to 13.6). | Whether steering of any kind weakens refusal here, with more directions. [Korznikov et al.](https://arxiv.org/abs/2509.22067) find this in other models. It matters for any steering defense. | GPU |
| The downstream tag reading reverses at high strength (+0.21, +0.21, −0.63, −4.30). | Whether steered states leave the normal range. Weaker steering at more layers would avoid it. | Small GPU |
| The raw vector scored 6.1 points below the cleaned one at strength 2, uncorrected for many tests. | Whether the perceived-role part does the work. ADR 0008 includes a raw arm. | With rank 2 |
| The routing-free arm rose 4.3 points at strength 2. | Whether holding expert routing fixed hides an effect. | With rank 2 |
| One layer was edited. | Many layers at once, as [RARE](https://arxiv.org/abs/2608.21236) does. | GPU |
| The vector was a difference of means. | A probe's weights instead. Dai finds that the two behave very differently. | With rank 2 |

### E3's positive control

| Observation | What could be tested | Cost |
| --- | --- | --- |
| Layers 6 and 16 differ in depth, edit site and steering strength. | Residual-stream steering at layer 16, then a layer sweep, to say which difference matters. | GPU |
| The sentence pair doesn't detectably predict outcomes across prompts (AUROC 0.59, 95% CI 0.49–0.69). | Build the direction from the model's own reasoning, the unused backup in ADR 0006. | GPU |
| Steering with the decision vector cuts success to 1.5%, but its effect on ordinary requests was checked only lightly. | Over-refusal and utility. This is a crowded area: [AlphaSteer](https://arxiv.org/abs/2506.07022) limits the edit to harmful inputs, and [Nasr et al.](https://www.usenix.org/system/files/usenixsecurity26-nasr.pdf) break 12 published defenses, most above 90%, with attacks that adapt. A new version would need both to add anything. | GPU |
| Only styled forged spans were steered. | Steer the whole user message, which a defender could do without locating the forgery. | GPU |

### Checks on saved data

| Observation | What could be tested | Cost |
| --- | --- | --- |
| The tag probe's level predicts success within a style; CoTness does not. | Replicate on new forgeries (rank 5). | With rank 5 |
| CoTness predicts skipped reasoning at layers 8 and 20 but not at 16. | Whether this holds on new data. | With rank 5 |
| The probe reads pasted reasoning as more CoT-like than rewritten forgeries. | How often real users paste raw reasoning, which sets the probe's false-alarm cost. | Data search |
| The filter was tested without an attacker who adapts. | An attacker who rewrites against it. [Jahed and Alouani](https://arxiv.org/abs/2602.00750) evade probes more than 93% of the time. | Paid generation |

## Defense ideas

| Idea | What is known | Status |
| --- | --- | --- |
| Strip control tokens from untrusted text | Usama et al. restore refusals with a careful version. Chen et al. find that attacks written without control tokens survive it. | Worth using. It does not cover CoT Forgery, which needs no control tokens. |
| Rewrite untrusted text | [Pai](https://arxiv.org/abs/2606.18530) finds paraphrasing cuts camouflaged injections by 55–84%. Here the rewriter mattered a great deal: 8.2% or 37.9%. | Open question: which rewriter properties matter, and whether an attacker can write text that survives. |
| Force the model to reason | Saved data bounds the gain at about 2.4 points if those prompts then behave like the rest. | Dropped for styled forgeries. Rank 1 could revive it for text placed in the real channel. |
| Train the model to rely on the tag | Only useful if H1 holds. [Wang et al.](https://arxiv.org/abs/2505.00626) find that role training often teaches shortcuts. [Kariyappa and Suh](https://arxiv.org/abs/2505.18907) and [ASIDE](https://arxiv.org/abs/2503.10566) add explicit role signals. | Waits for rank 2. See [reliance shaping](protocol.md#follow-up-beyond-this-sprint-reliance-shaping). |
| Flag text whose perceived role and real tag disagree | [Edelman et al.](https://arxiv.org/abs/2610.40396) do this for role spoofing. Check B shows it can't separate forged from pasted reasoning. | Promising for tool output, where real reasoning should never appear. |
| Combine a filter with steering | Steering used only when a filter fires would cost less utility, but then the filter can be evaded. | After ranks 4 and 5. |

## Sources and how they were searched

The searches behind this page are in the protocol's [related-work check log](protocol.md#related-work-check-log). They were web searches and partial reads. A statement that nobody has tested something means only that the parts read did not show it.
