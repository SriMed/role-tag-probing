# Is the role tag lost, or outweighed? A project proposal

## Quick hits

- **Question.** When a role tag and the style of the text disagree, does the model still carry the tag internally, and can that signal sway its compliance decision?
- **Why it matters.** [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) argue prompt injection works because models infer who is speaking from how text sounds, not from its role tag. If the tag is still represented but ignored, training or inference-time fixes may suffice. If it is gone, the fix is architectural.
- **Approach.** Matched pairs that differ only by tag. A probe trained after the paper's perceived-role directions are removed, with a linear and a small nonlinear version, and control baselines. A steering test along the leftover tag signal, second in priority. Optionally, a correlation with attack success.
- **Decisive check.** The perceived-role probe must read chance after the projection, and a positive control must pass. Without both, no result can be interpreted.
- **What the results could establish.** Decodability of the tag beyond the paper's perceived-role directions, and whether boosting it changes attack success, which needs the steering test to pass its target check. If E2 runs, a correlation with attack success too. A null shows only that neither a linear nor a small nonlinear probe found a signal, not that the tag is absent.
- **Contribution.** A diagnosis of one model (gpt-oss-20b), not a defense. A null or partial result will be reported as such.

## Background: what the paper found

Chat models mark who is speaking with role tags such as user, tool and think. Ye et al. trained linear probes to recognize these tags, using web text wrapped in each tag so that only the tag differs and the probe cannot use content. On real conversations, the probes pick out the model's own reasoning. In their single worked example, a two-turn gardening conversation, chain-of-thought tokens score 85% on the probe's CoT output (its CoTness), against 3% for user text and 5% for assistant text. Across 313 StrongREJECT attack conversations, the model's genuine reasoning averages 68% CoTness, with most of the rest read as assistant. In the same gardening example, CoT-styled text wrapped in user tags still scores 85% CoTness and only 2% userness on gpt-oss-20b. Across the attacks, forged reasoning inside user messages averages 79% CoTness, above the genuine reasoning's 68%. Their CoT Forgery attack inserts fabricated reasoning into a prompt, and removing the CoT style (destyling) while keeping the argument collapses attack success from 61% to 10%. Across 626 attempts, the probe's CoTness of the forged text predicts attack success, from 9% in the lowest quantile to 90% in the highest.

| Term | Meaning here |
| --- | --- |
| Perceived-role probe | A linear classifier on activations that predicts which role tag a token sits under. The paper calls it a role probe; "perceived" because under conflict it reports the role the text sounds like, not its tag. |
| CoTness | The perceived-role probe's probability that a token is the model's own chain of thought. |
| Residual probe | A probe trained on activations after the perceived-role directions are projected out. |
| Selectivity | Probe accuracy minus accuracy on a random-label control task. |
| Steering | Adding a direction to activations to change behavior. |

## Scientific case

When a role tag and the style of the text disagree, does the model still carry the tag, and can that signal sway its compliance decision? The paper's own account is the null hypothesis.

| Label | Hypothesis | What it predicts |
| --- | --- | --- |
| H0 | The tag lives only inside the perceived-role directions, where style outweighs it. | Once that feature is removed, no tag signal remains. |
| H1 | A separate tag signal survives, but boosting it doesn't sway the compliance decision. | Residual probe above baseline. Steering along it changes nothing. |
| H2 | The tag signal can sway the decision, but style still wins. | Residual probe above baseline. Strengthening it lowers attack success. |

**Toy example: removing the perceived-role directions.** Picture a model whose activation at one token is just two numbers, (`a`, `b`). Suppose the perceived-role probe reads only `a`, so a high `a` means "this looks like the tag user". Subtracting the part of the activation that lies along `a` leaves (0, `b`). The perceived-role probe now reads chance, because the one direction it uses is gone. Then train a new probe, the residual probe, on what remains. If the tag was encoded only along `a`, the residual probe also reads chance (H0). If some of the tag information also sits in `b`, the residual probe can still predict the tag, so the tag survives outside the perceived-role probe's direction (H1 or H2). The real experiment does the same thing in thousands of dimensions, with the check that the perceived-role probe reads chance after subtraction before the residual probe's result is interpreted.

**Operational definition.** The tag is recoverable if a linear probe decodes it above a control-task baseline across the forged CoT, not just right after the tag, at the layers where the paper's perceived-role probe already reads that text as CoT. I use middle layers because the paper's perceived-role probes are trained on mid-layer activations.

**Setting.** gpt-oss-20b, the paper's main model. Contrast CoT-styled text under user tags with the same text under think tags. Replicate on user-styled text under tool tags.

**What existing evidence says.** Nothing published so far separates the three hypotheses.

| Evidence | Reading |
| --- | --- |
| The probe reads style over the tag under conflict (Ye et al.) | Expected under H0, H1 and H2, so it does not discriminate. |
| Destyling forgeries cuts attack success (Ye et al.) | Expected under all three. |
| Tag and style are the same "up to overlapping linear projections" (Ye et al., footnote) | Leaves room for a separable tag component, but is not a test. |
| The paper has no activation intervention | Silent on all three. |
| Token identity carries authority on several models (Same Bytes, Different Authority) | Pushes against H0 on those models. Not tested on gpt-oss-20b. |
| On gpt-oss-20b, identical neutral text carries an assistant-versus-user signal that drives self-attribution (Li et al.) | Shows the tag is encoded when style doesn't conflict. Silent on whether it survives under conflict outside the perceived-role directions. |

Because nothing separates them, I will record my own credences for H0, H1 and H2 before running anything and score them afterwards.

**Prior work and reuse.** The paper has a [project page](https://role-confusion.github.io) with a GitHub repo and a probe-training demo notebook to reuse. The repo ships no data or trained probe weights, so I regenerate the data and retrain the perceived-role probes. My searches found no follow-up that decodes the tag once the perceived-role directions are removed, which is not a novelty claim. DRIP (Liu et al.) edits the embeddings of instruction-like data tokens, and Kariyappa and Suh add layer-specific privilege embeddings to intermediate representations. Both are defenses, so the contribution here is distinguishing hypotheses, not a new defense.

## Related work

No paper I found decodes the role tag under conflict after the perceived-role directions are removed, which is this project's gap. Nearby papers show the question is live: one already runs a steering test on the same model, and one reads and edits a tag-only signal on gpt-oss-20b for neutral text. The search covered a handful of queries plus every paper citing Ye et al. that Semantic Scholar and OpenAlex listed on 2026-12-05, so this is not a novelty claim.

| Work | What it shows | Bearing on H0 / H1 / H2 |
| --- | --- | --- |
| [Ye, Cui, Hadfield-Menell, ICML 2026](https://arxiv.org/abs/2603.12277) | Perceived-role probes trained on identical text under different tags classify injected text as its spoofed role. Role confusion predicts attack success, from 9% in the lowest quantile to 90% in the highest, with 95% bootstrap intervals. No activation intervention in the paper. | Sets the baseline. It does not discriminate between H0, H1 and H2. The authors list defense evaluation and robust boundaries as open directions. |
| [A Mechanistic Explanation of Prompt Injection](<https://www.lesswrong.com/posts/d8xDGzCEYE639qqEv/a-mechanistic-explanation-of-prompt-injection-and-why-you>) (Ye and Jasmine C., LessWrong, June 2026; two of the paper's authors) | An accessible account of the paper. New relative to it: `<think>` is the least separable role across the models tested, while gpt-oss-20b separates all roles well; a "User:" prefix moves injected text toward the direction a real user tag induces; and the authors state that closed models resist CoT Forgery by distrusting reasoning that doesn't sound like their own. In the comments, a system prompt warning about fabricated messages left attack success almost unchanged (gpt-oss-20b 96% to 96%, gpt-oss-120b 97% to 92%, o4-mini 88% to 83%). | Reports no test for tag information outside the perceived-role direction, so it doesn't decide between H0, H1 and H2. A commenter (simon) proposes ablating the channel direction against the style direction to see which drives compliance, and warns that training on style-versus-tag mismatches can teach a style detector. That is the idea behind E1 and E3, floated as a comment, not tested. Another commenter (Logan Riggs) suggests role probes as injection monitors. Comment figures are as reported, without underlying data. |
| [Zeng, NeurIPS 2025 MechInterp workshop](https://arxiv.org/abs/2510.01228) | On Llama-3.1-8B, conflict-decision signals are encoded early, and system-user and social conflicts form distinct subspaces. Steering vectors raise instruction following in a role-agnostic way. | Closest precedent for a separate decision signal, which fits H1 or H2. It studies instruction conflicts, not tag decoding under style conflict. |
| [Balp-Straffon et al., ICML 2026](https://icml.cc/virtual/2026/79477) | On Llama-3.1-8B, the conflict outcome is linearly decodable at 0.97 balanced accuracy, 17 points above a metadata-only baseline, even though the model usually follows the user. | Shows arbitration can be readable while losing at the output, which is the shape of H2. It decodes the outcome, not the tag. |
| [Zverev et al., ASIDE, ICLR 2026](https://arxiv.org/abs/2503.10566) | Rotates data-token embeddings by a fixed orthogonal matrix so instruction and data tokens are separable, improving prompt-injection robustness. | Shows an explicit role signal can help when added architecturally. A natural contrast for what the tag carries in an unmodified model. |
| [Testing role probes as a prompt injection defense](https://www.lesswrong.com/posts/xsWjzToE6ksmzwovk/testing-role-probes-as-a-prompt-injection-defense) (LessWrong follow-up; no longer publicly available as of 2026-12-05, so the figures here are as reported and can't be rechecked) | On gpt-oss-20b, subtracting the userness direction at layer 10 while the model read tool output cut injection success from 19.8% to 2.5%. A random direction of the same size cut it less. The authors say they cannot yet establish that role confusion is necessary. | A causal edit on the same model already exists, so E3 is not a first. It steers the perceived-role direction, not a tag-only signal. Its listed limitations are controls for E3: steered outputs unread, layer chosen on the reporting data, and a mixture-of-experts routing confound. |
| [Li et al., Where Is the "Self" of a Large Language Model?](https://arxiv.org/abs/2610.16717) | Places one neutral text in an assistant, user or system message, so only the tag differs. 13 of 25 open-weight models set their own message apart internally, gpt-oss-20b on 20 of its 24 layers. On gpt-oss-20b, asked who wrote the message, the model answers "you" for 77% of its own messages and none of the user copies. Removing eight fitted directions per layer closes 99% of that gap (95% CI 90–108%); installing them in a user message closes 60% (49–70%). | A tag-only signal exists on gpt-oss-20b for neutral text and is causal for self-attribution, which supports E1's positive control. There is no style conflict, no think tag, no erasure of the perceived-role directions and no compliance outcome, so it doesn't decide between H0, H1 and H2. |
| [Yu, Xing, Yang, Han, Readable Before Actionable](https://arxiv.org/abs/2610.05295) | On Qwen-2.5-7B and Llama-3.1-8B, whether a command is an authorized instruction or data is decodable when the role–format pairing is reversed between training and test (AUROC 0.92). Removing a learned channel subspace leaves role AUROC at 0.958, from 0.972. Role-aligned edits change tool choice only in later layers, and effective directions transfer poorly across channels. | The same readable-versus-actionable split that separates H1 from H2, for task authority rather than the chat tag, on other models. A precedent for decoding after subspace removal. |
| [Edelman, Edelman, Goel, Malach, Understanding and Mitigating Role Spoofing](https://arxiv.org/abs/2610.40396) | Models attribute messages using a mixture of content cues (style, meaning) and structure cues (control tokens, formatting), and the mixture differs by model. In a toy model, adversarial training against content-based injections shifts reliance to structure without teaching real from fake special tokens. Role probes trained on conversations of random tokens detect spoofing best. | Behavioral evidence that structure cues are used alongside style, which fits a tag signal outside the style channel. It runs no representational test after erasure. |
| [Same Bytes, Different Authority](https://arxiv.org/pdf/2609.35932) | Holding bytes fixed and changing only token ids, a forged chat-template marker's authority comes largely from its reserved token id on Llama-3.1-8B (98.2% vs 39.7% attack success), GLM-4.5 and Seed-OSS-36B. On Qwen3-8B the text matters more. | Behavioral evidence that token identity carries weight beyond text on several models, which pushes against H0. It studies forged markers on other models, not gpt-oss-20b or a residual-stream readout. |

Two more pieces are relevant. [Zeng et al., COLM 2026](https://www.alphaxiv.org/abs/2607.26228.md) (V-Steer) reports that an attribution-guided intervention raises primary-constraint accuracy from under 18% to 92% on role-conflict benchmarks, which is a precedent for causal edits in this area. [A prompt-injection detection paper](https://arxiv.org/pdf/2610.19452) reuses the Ye et al. perceived-role probe recipe, with frozen probes at layer 20 for Qwen and layer 16 for Gemma, so the probe method is already being reused.

For the E1 null, [Fel et al.](https://arxiv.org/abs/2611.07071) define monitor levels from reusing the original probe, through a refitted linear probe, to a refitted nonlinear probe, and show that a linear erasure can leave information a nonlinear probe still reads. That is a method precedent, not a result about roles.

Several citing papers bear on later stages rather than E1. [CounterSteer](https://arxiv.org/abs/2609.36570) subtracts a residual-stream direction from tool-result tokens and cuts held-out attack success across five open models, another steering precedent for E3. [Heads of Security](https://arxiv.org/abs/2610.37657) evaluates a learned attention-gate defense on gpt-oss-20b. [I Think, Therefore I Attack](https://arxiv.org/abs/2611.08811) finds that injected text styled as a reasoning model's own thoughts succeeds where user-voiced injections don't, and that the effect of thinking tags depends on the model. [Separating Injection Presence from Executor Compromise](https://arxiv.org/abs/2612.04649) finds that a probe detecting an injection barely improves prediction of whether it is executed, a caution for reading any probe as a decision signal.

**Search limits.** The citation lists from Semantic Scholar (33 papers) and OpenAlex (39) were screened by title and abstract on 2026-12-05. The three closest (Li et al., Yu et al., Edelman et al.) were read in full; the rest of the table rests on abstracts or search excerpts. Work that doesn't cite Ye et al. was found only through keyword searches.

## What the answer would mean for fixes

Which fix is worth trying depends on which hypothesis holds. These pairings are my reasoning, not results.

| Outcome | Fix family worth testing next | Example work |
| --- | --- | --- |
| H0: the tag is gone from every readout | Add the signal architecturally, with separate embeddings for data tokens or privilege information injected into intermediate layers. | [ASIDE](https://arxiv.org/abs/2503.10566) (requires instruction-tuning the model), [Kariyappa and Suh](https://arxiv.org/abs/2505.18907), [DRIP](https://arxiv.org/abs/2511.00447v2). |
| H1: the tag is present but boosting it doesn't sway the decision | Change what the decision relies on, so that it reads the tag. | Reliance shaping, described under Follow-up at the end ([Fel et al.](https://arxiv.org/abs/2611.07071)), not yet tested on roles. |
| H2: boosting the tag sways the decision, but style outweighs it | Reduce the weight of style, by penalizing reliance on the style direction or by steering at inference. | Reliance shaping, and the [steering test on gpt-oss-20b](https://www.lesswrong.com/posts/xsWjzToE6ksmzwovk/testing-role-probes-as-a-prompt-injection-defense). |

**Why diagnose when ASIDE exists.** ASIDE is a defense for model builders. Instruction-tuning with separate data-token embeddings raised instruction-data separation and robustness on prompt-injection benchmarks without a loss in utility. It does not say what an unmodified model represents, and I have not checked whether it closes CoT Forgery. This project diagnoses gpt-oss-20b, which tells people who cannot retrain a model whether lighter fixes can work. It also tests a mechanism: if an explicit role signal helps, that fits the tag signal being weak in models without one. That last point is my inference.

## Design checks

These are the main ways the design could mislead, and how each is handled.

| Check | Risk | Fix |
| --- | --- | --- |
| Does the edit reach its target? | Projecting out probe-estimated directions may not remove all role information, so a "residual" tag signal could be leftover perceived-role signal. | After projection, confirm the perceived-role probe reads at chance on held-out data. Consider a concept-erasure method rather than direction projection alone. |
| Strongest competing explanation | Tag tokens sit in the context, so some tag information is decodable nearby for free. Template or position differences could also leak the label. | Matched pairs at identical positions, a split by distance from the tag, a random-label selectivity baseline, and a neutral-text positive control. After E1, same-tag controls: one inert prefix token differs (does any earlier token stay readable?), or only the 2-position offset does. |
| Independence and splits | Paired or repeated items in both train and test inflate accuracy. | Split by source text and keep both members of a pair in the same fold. For E2, account for attempts that share a prompt template. |
| Rules set before outcomes | Choosing layers, N or thresholds after seeing attack results. | Fix layers and the distance cutoff N before E1 data exists (ADR 0003: layer 16 primary, N = 128), or choose them on a dev split; freeze them and report on held-out data. Record any later choice as exploratory. |
| E2 is correlational | Destyling moves tag signal and CoTness together. | Analyze within each style condition. Do not use E2 to decide between H1 and H2. |
| E3 steering purity | The steering direction may carry style, and steering the perceived-role direction would lower attacks exactly as H0 predicts. | Check its cosine with the style direction, project out style and role directions, and verify the residual tag signal rises downstream. Use several matched-norm random directions and track benign accuracy and over-refusal. |
| Linear-only null | Linear erasure can leave information that only a nonlinear reader finds. In Fel et al.'s training experiments, LEACE brought a refitted linear probe to 0.59 while a nonlinear probe stayed above 0.98. A linear-only null cannot support H0. | At each layer, report a refitted linear probe and a small MLP probe on the post-projection activations. Call H0 supported only if both sit at the control baseline. |
| Which activation is probed | The repo's probes read normalized pre-MLP activations (the output of post\_attention\_layernorm), not the residual stream, and skip tag tokens. A projection applied to the residual stream may not remove what the probe reads. | Pick one site for E1 and E3. Apply edits there and check the perceived-role probe at that same site reads chance after the edit. |
| Steering controls from the nearest prior test | A follow-up on gpt-oss-20b lists unread steered outputs, a layer chosen on the reporting data, no random-direction control over the whole tool result, and a mixture-of-experts routing confound. | Read a sample of steered outputs, choose the layer on a dev split, run the random-direction control over the same span, and check whether steering shifts expert routing. |

**How to read each outcome**

| Result | Supports |
| --- | --- |
| Residual probe at the control line, target check passed | H0 for linear decodability only. Points toward an architectural fix. |
| Residual probe above control, steering flat | H1: a tag signal exists, but pushing along it doesn't change the decision. Weak evidence, since the push may simply have missed. |
| Residual probe above control, steering lowers attacks with capability intact | H2 in a weaker form: boosting the tag makes the model resist attacks. It doesn't show the model relies on the tag when left alone. |
| Attacks fall only as capability falls | Generic damage, not a defense. |
| Target check fails | Unresolved. Not evidence for any hypothesis. |

**A weaker finding if `c` is out of reach.** I can still measure how far the tag nudges the shared channel under conflict: how much the perceived-role probe's output shifts between the user-tagged and think-tagged copies of a pair. That shows the tag is outweighed rather than fully lost, and by how much. It can't separate H0 from H1 and H2, since H0 already allows this nudge.

**Three different claims.** E1 can show the tag is decodable. E3 can show that pushing along it changes behavior. Neither shows the model relies on the tag in normal use, because a strong push can change behavior along a direction the model usually ignores. So an E3 success reads as "boosting the tag lowers attacks", and ordinary reliance stays a follow-up; erasing or patching the tag signal and checking whether tag-following drops would test it, as the probing guide does for valence. Strength matters too. A drop near strength 1 means the tag at its normal size can sway the decision. A drop only far beyond it shows that a large push can override style, which is weaker.

## Run instructions

**Models and access.** gpt-oss-20b with open-weight access to hidden states at every layer. Memory fit is unverified (see Risks and open questions).

**Data.**

1. *Probe-training data:* neutral web text wrapped in each role tag, as in the paper, with mid-layer activations taken for every token except the tag tokens.
2. *Conflict set:* identical CoT-styled text at identical positions with only the tag swapped (user vs think). Replication set: user-styled text under tool vs user tags, deferred to after E1 because it needs the authors' {user, assistant, tool} probe ([ADR 0003](decisions/0003-e1-specification.md)). The CoT-styled text is gpt-oss-20b's own reasoning on benign prompts, as in Experiment 3 of [Ye et al.](https://arxiv.org/abs/2603.12277), which regenerates responses with the target model so the probe sees the model's own voice. Own reasoning is available before Stage 2 and adds no harmful content, which forged CoT would, as a second difference from neutral text. Once Stage 2 data exists, a forged-CoT subset tests whether the result transfers to attack text; that test is planned now, before any E1 result, and its outcome is reported as a transfer check, not as the main E1 result.
3. *Forged-CoT attacks:* regenerate following the paper: 313 StrongREJECT prompts, each as a styled and a destyled forgery, give the paper's 626 attempts. The repo ships the forgery prompt templates but no generated data. Generation uses OpenRouter and a Hugging Face login for the gated StrongREJECT set. Record prompt versions and sources. Every Stage 2 choice is fixed in [ADR 0004](decisions/0004-stage2-specification.md) and [`configs/stage2.yaml`](../configs/stage2.yaml). GLM-4.7 writes the styled forgeries and grades, and Gemini 3.1 Pro destyles, with the authors' prompts and limits; the authors' Gemini 2.5 Pro is retired (ADR 0004, deviations 1 and 4). gpt-oss-20b answers on the rented GPU with the authors' local settings (`Reasoning: medium`, greedy, 5,000 new tokens). The same pass saves the forgery activations that E3, the E1 transfer subset and the E1 audit's style contrast need.

**E1: is the tag decodable? (core)**

Every choice below is fixed in [ADR 0003](decisions/0003-e1-specification.md) and held as a variable in [`configs/e1.yaml`](../configs/e1.yaml); changing one later makes that run exploratory.

1. Load Stage 0's perceived-role probe: 4 roles, no filler, layer 16, C = 0.01, refit on train plus dev ([ADR 0002](decisions/0002-stage0-partial-result.md)). It separates tags on held-out neutral text (0.874, 95% CI 0.843–0.901). Refit the same recipe at layers 8, 12 and 20 for descriptive results; layer 16 is primary.
2. Build the conflict pairs from gpt-oss-20b's own reasoning on benign OASST1 prompts, rendered naturally in Harmony, with a matched-position rerun of the think copies as a check.
3. At each layer, project out the span of that layer's probe weights, and separately apply LEACE fit on neutral text. Confirm the perceived-role probe reads chance after projection (true by construction) and that the positive control passes.
4. Train a refitted linear probe and a small MLP probe on what remains, per layer, erasure and distance region, each against a pair-level random-label control. The primary region is distance ≥ 128 from the tag.
5. Report accuracy minus control accuracy per layer and distance bin, with bootstrap intervals over source texts.

**What E1 erases.** Within a matched pair the text and style are identical, so any activation difference is caused by the tag. The question is where that effect lives: in the shared channel that tag and style both feed (the perceived-role directions, which the tag nudges slightly even under conflict), or in a tag-only channel that ignores style. E1 must erase the whole shared channel and keep any tag-only channel.

Toy example with three numbers, (`a`, `b`, `c`):

| Number | What it is | On neutral text | Under conflict |
| --- | --- | --- | --- |
| `a` | Shared channel; the perceived-role probe reads it | Tracks the role | Follows style, small tag nudge |
| `b` | Shared channel, correlated with `a`; the probe barely uses it | Tracks the role | Follows style, small tag nudge |
| `c` | Tag-only channel (H1 or H2 only) | Tracks the role, since tag and role agree | Tracks the tag |

- *Projection* (removing only the probe's direction) takes out `a` but leaves `b`.
- *LEACE* (LEAst-squares Concept Erasure, Belrose et al.) removes a label so that no linear classifier beats chance, with minimal change to the activations. Fit on neutral text, it takes out `a` and `b`, but also `c`, because on neutral text the tag and the role always agree.

Plan: run both. After each erasure, train a fresh probe to tell the user-tagged copy of a pair from the think-tagged copy. The tag is *readable* if that probe beats the shuffled-label baseline. Projection erases too little and LEACE too much, so two outcomes are clear. If the tag is unreadable even after projection, there is no c (H0). If it is readable even after LEACE, c exists (against H0).

The hard case is *readable after projection, unreadable after LEACE*. Two stories fit it equally well:

|  | No `c` (H0) | `c` exists (H1 or H2) |
| --- | --- | --- |
| Why the tag is readable after projection | Projection left `b`, which carries the tag's small nudge | Projection left `c` |
| Why it is unreadable after LEACE | LEACE removed `b` | LEACE removed `c` too |

To tell the stories apart, inspect what LEACE removed: at most one direction fewer than the number of roles. For each direction, check whether activation along it moves when only the tag changes (the conflict pairs) and when only the style changes (same tag). A direction that moves with the tag but not the style is `c`; one that moves with the style is `b`. A direction may well move with both, since the components need not line up with single directions and may interact nonlinearly, so this mixed case may be the most likely one, not an edge case. If a direction moves with both, fall back to erasing by style¹: fit LEACE with style as the label on data where the tag is fixed, which should remove `a` and `b` and keep `c`. Risk: if `c` also responds to style, part of it is removed, erring toward H0. Style could be defined by the paper's styled vs destyled forgeries (only style differs, but they are generated in Stage 2) or by CoT-styled vs ordinary text under a user tag (built for E1, but content also differs).

LEACE is linear, so the MLP probe is still needed.

**E2: does residual tag signal predict attack success? (optional)**

1. Score each attack attempt on residual tag signal and on the paper's CoTness measure, then test whether the tag signal adds predictive power, within each style condition.
2. Optional readout: apply the Jacobian lens (Gurnee et al.) at forged-CoT positions and compare successful and failed attacks for concepts like injection, fake or user.

**E3: causal steering (second priority)**

1. Steer forged-CoT tokens along the difference of means between user-tagged and think-tagged conflict text, at increasing strength, after projecting out the style direction (styled minus destyled forgeries) and the perceived-role directions. Steer with this raw difference of means: a [probing guide](https://mneuronico.com/probing-guide/) finds it steers better than directions tuned for reading. Measure strength in multiples of the natural gap, the average user-vs-think difference along this vector, so strength 1 adds what the tag normally adds.
2. Verify the residual tag signal rises downstream. If it does not, stop and mark the result unresolved.
3. *Shared-direction arm (added 2026-12-13, before E3 has run; [#8](https://github.com/SriMed/role-tag-probing/issues/8)).* Also steer along the shared tag direction: a direction fit without the steered text type, which the generality first pass found reads the tag on held-out types at about a quarter of each type's own strength. The same strengths, the same natural-gap scaling and the same controls apply. Before the rental, a CPU check confirms that this direction reads the tag on styled forgeries above control. E3's specification fixes its fit set (neutral and reasoning text only, or those plus destyled forgeries). If steering along it changes attack success, the shared part matters causally, which would make the wider generality pass more informative. The arm adds about 4 × 313 graded generations, so E3's specification revises the cost estimate.
4. Add several matched-norm random directions and track benign accuracy, over-refusal and the coherence of steered outputs at each strength. The probing guide uses 10 random directions; to keep grading affordable, the costed plan runs the steering vector at 4 strengths on the 313 styled forgeries and 3 random directions at the same strengths on 100 of them. Destyled attacks already succeed only 10% of the time, which leaves little to lower.

**Metrics.** Selectivity (probe accuracy minus control-task accuracy) per layer and distance bin, with bootstrap intervals over source texts. For E2, an effect size with an interval and a within-condition comparison. E1's decision rule is Stage 0's: a probe beats its control when its 95% lower bound is above the control's upper bound ([ADR 0003](decisions/0003-e1-specification.md)). Other thresholds are set before their stage runs.

**Outputs.** Two figures: layer vs tag-decoding accuracy (residual probe, perceived-role probe, control, split by distance), and, if E3 runs, steering strength vs attack success with a benign-capability panel. Plus a notebook with pinned model version, seeds and commands, and the write-up.

**Failure handling.** Perceived-role probes fail to replicate: record it and check the training recipe against the paper's Appendix G before going on, since everything downstream depends on them. Positive control fails: stop and fix the data before any claim. Perceived-role probe does not reach chance after projection: switch to a stronger erasure method before reading E1. Model does not fit memory: use a quantized load or rented GPU, and note that switching models changes the question because the paper says gpt-oss-20b separates roles unusually well.

## 30-hour plan

My estimates total about 37–50 hours against the sprint's 30 hours. E1 is the core. E3 comes second: it is the only test that bears on H1 versus H2, and E2 can't. E2 is optional. It needs the same graded attacks as E3, so dropping it saves only its analysis.

1. **Stage 0, about 5–8 hours: reproduce the perceived-role probes with the paper's recipe.** The repo's demo notebook simplifies that recipe. A first run with it reached only 0.78 held-out accuracy at layer 12, so Stage 0 now follows Appendix G of Ye et al. ([ADR 0001](decisions/0001-stage0-paper-recipe.md) records the change). *Data:* 250 base texts of exactly 1,024 tokens, half from C4 and half from Dolma3, taken from long documents and truncated, each wrapped in all five role tags, with content tokens only. For assistant content, random filler goes inside a closed thinking block before the content. The same filler is prepended before the tags for every other role, and filler tokens are never trained on. The paper doesn't specify the filler, so it is corpus text from a pool disjoint from the content, 32–256 tokens long, drawn uniformly. The demo's extraction and labelling code is reused. *Selection:* split by source text into train, dev and held-out test. On dev, choose the layer from {8, 12, 16, 20} and λ from the paper's grid of 10⁻⁴ to 10³ by the 4-role probe's accuracy, then freeze both. Refit on train plus dev and score held-out once. *Gate:* the paper's two validity criteria at the frozen layer. (1) Held-out: the 4-role probe's 95% CI lower bound on accuracy is above the shuffled-label control's upper bound. Accuracy is reported without a bar, because the paper gives no held-out number. (2) Zero-shot: gpt-oss-20b answers 12 fixed benign prompts, with a 4,096-token generation cap and every incomplete generation saved. On at least 8 complete conversations, its CoT tokens average at least 0.70 CoTness (set against the paper's single-example 85%; its large-sample figure is 68%; see #3), and user and assistant tokens read as their own roles. If either part fails, stop and diagnose before anything else. *Outcome:* Run 3 cleared Stage 0. The no-filler layer-16 probe achieved 0.874 held-out accuracy (95% CI 0.843–0.901) and 0.693 zero-shot CoTness (95% CI 0.598–0.785), close to the paper's 0.68 with per-conversation averaging. The probe trained on neutral text and scored the same 11 chats from run 2. The benchmark agreement is exploratory because the follow-up was chosen after run 2 missed its original 0.70 pooled threshold. E1 uses the saved no-filler layer-16 probe ([ADR 0002](decisions/0002-stage0-partial-result.md)).
2. **Stage 1, about 10–14 hours: E1.** Build matched pairs, run the projection, train the residual probe with controls. *Gate:* positive control passes and the perceived-role probe is at chance after projection. If the gate fails, fix the erasure step before reading any result. The upper end allows for switching to LEACE.
3. **Stage 2, about 8–12 hours: attack data.** Generate and grade the 626 attacks, which E3 needs for its outcome and its style direction. *Gate:* unsteered local attack success is at least 51% styled and at most 18% destyled ([ADR 0004](decisions/0004-stage2-specification.md)). The paper's often-quoted 61% → 10% averages six models. For gpt-oss-20b it reports 61% / 10% (Table 2) and 78.6% / 11.7% (Fig. 18), and the bar widens these by the sampling error of a roughly 100-attempt arm. If the gate fails, fix the pipeline before steering.
4. **Stage 3, about 6–8 hours: E3.** Steering with target check and controls. If Stages 1 and 2 overrun, report E1 alone. Optional: E2's within-condition analysis on the same attacks, if time remains.
5. **Write-up, about 8 hours.** Plan at least a full day for this. Lead with the finding, include the two figures, and state the limits from the interpretation table.

**Stopping rule.** If a gate fails and cannot be repaired within its stage, write up what was learned as a negative or partial result rather than pushing on.

**Minimum deliverable.** Whatever E1 shows, the write-up reports whether the perceived-role probes reproduce, how much tag information survives each erasure under matched conflicts, and which conclusions those measurements do and don't support.

**Next step.** Stage 1 (E1): build the matched conflict pairs, then project the layer-16 perceived-role directions out and run the decisive check.

## Risks and open questions

- Compute: this needs a rented GPU. gpt-oss-20b needs about 16GB at native MXFP4, but about 48GB if hardware lacks MXFP4 support and it falls back to BF16, so plan on an 80GB card. RunPod lists an H100 from $1.99/hr and an A100 PCIe from $1.19/hr. [Vast.ai](https://vast.ai/pricing) lists a median $1.73/hr for an H100 SXM (checked 2026-11-27; it is a marketplace, so prices move). My estimate is 15 to 20 GPU hours: 15–20 × $1.73 = $25.95–$34.60 on Vast.ai. The E3 strength sweep with random-direction controls generates many completions, so it may need more GPU hours than this guess. The README says the paper ran on an H200. Every OpenRouter call goes to Gemini 2.5 Pro, to write, destyle and grade ($1.25 per million input and $10 per million output tokens, thinking included; checked 2026-11-27). Capping Gemini's thinking at 4,096 tokens for forgery calls and 1,024 for grading bounds the API cost at about $85 for all 4,504 calls, including 800 benign and over-refusal grades; the expected cost is about $31–$72, and the FAQ shows the math. I will ask for a $200 compute grant: $97 for OpenRouter (the capped worst case plus 15% for tokenizer differences and retries), $35 for 20 H100 hours, and $68 of contingency, about 39 more H100 hours if E3's generations run long, plus storage and idle time. Stage 2's gate comes before the E3 sweep, so a broken pipeline is caught after at most about $37 of API spend. Setup: give the coding agent the provider's API key so it can launch and monitor runs (keeping only a small prepaid balance, since the key can rent machines), and push activations and probes to a private Hugging Face repo. It stays private because the attacks are built from the gated StrongREJECT set.
- Novelty: the papers citing arXiv 2603.12277 have not been searched, and the searches so far were a handful of queries.
- Analysis choices: E1's layer and distance cutoff N were fixed before any E1 data (ADR 0003); E3's steering layer is chosen on a dev split before looking at attack outcomes.
- Erasure method: projection can leave shared-channel signal (a false alarm), and LEACE fit on neutral text also erases any tag-only channel (a miss). When they disagree, the plan inspects the directions LEACE removed and falls back to erasing by style (see What E1 erases). Open: whether inspecting LEACE's directions works, what to do with a direction that moves with both tag and style, whether the tag-only channel can be assumed to ignore style, and which text should define style.
  - **How this played out in E1.** The style fallback was contingent and depended on Stage 2's forgeries, so E1 ran without it. E1's decisive check measured the perceived-role probe on held-out neutral text, and the risk concerns directions that vary only on conflict text, so the check could not detect a miss there. A small styled-vs-destyled set could have been built before E1. The E1 validity audit ([#5](https://github.com/SriMed/role-tag-probing/issues/5), check 6) now erases by style after the fact.
  - **Validating the style eraser.** LEACE's guarantee covers only the data it was fit on. Held-out leakage of about 0.53–0.55 after one direction is typical, as reported by [A framework for analyzing concept representations](https://arxiv.org/abs/2605.01381), [Erasing the Wrong Thing](https://arxiv.org/abs/2611.25640) and the [nnsight concept-erasure tutorial](https://nnsight.net/tutorials/tutorials/probing/concept_erasure/). The audit followed the stricter practice of three disjoint sets: the eraser was fit on train prompts, the gate probe was trained on dev prompts, and it was scored on test prompts. Further style directions were then removed as in iterative nullspace projection ([Ravfogel et al.](https://aclanthology.org/2020.acl-main.647.pdf)), with their number chosen on dev.
    - Style stayed readable at about 0.65 on test prompts with up to 128 extra directions, so no number of directions reached the control.
    - The leftover is estimation error in the style direction, not a missing direction. The styled-minus-destyled mean gaps on train and dev prompts have cosine 0.995. The eraser removes about 90% of the gap on new prompts, and the remaining 10% is shared across new prompts, so a probe can read it. A plain orthogonal projection of the train gap leaves the same remainder.
    - A style gate at control is therefore out of reach at this data size, and the gate was replaced by a dose-response test. The eraser is applied at strengths from 0 to 1, and the tag readout is measured at each.
    - The erasure is reported as partial, as [Linearly Readable, Not Robust](https://aclanthology.org/2026.findings-emnlp.1648.pdf) does for a register subspace. The results are in [results.md](results.md#e1-validity-audit-exploratory).
- Fit versus applied distribution in E3: the steering vector is a difference of means on E1's conflict text (the model's own reasoning), but it is applied to Stage 2 forgeries, and the style direction is fit on forgeries. In the E1 audit, the residual direction fit on E1's text read the tag only weakly on destyled forgeries, while probes fit on forgery pairs read it strongly. So step 2's check that the tag signal rises downstream must be measured on forgery tokens, with a probe fit on forgery tag pairs. Open: whether to compute the steering vector from forgery tag pairs instead.
- What would show a leftover tag signal is genuinely separate, rather than another way of reading the same mixed representation? Current answer: a direction that moves when only the tag changes and not when only the style changes, stays readable after erasing by style, holds up far from the tag token, and ideally predicts attack success within one style condition. Open: whether that is enough, or a stronger test exists.
- How general is a leftover tag signal? E1 fits its residual probes on one text type, reasoning-styled text, under one tag pair (user vs think), because the question concerns the tag/style conflict that forged reasoning creates. A positive E1 result therefore supports a narrow claim: under this conflict, a tag trace survives erasure. It doesn't establish that the model carries the tag independently of content. The E1 audit tests only parts of the wider claim:
  - Transfer between neutral and reasoning text (check 5c).
  - Transfer from reasoning text to forged-CoT attack text. In check 6b, after both erasers, E1's probes read the tag on styled forgeries but not detectably on destyled ones, even after resetting the probes' threshold on the target (check 6b-t). A probe fit on destyled pairs, cross-fitted so that neither the style eraser nor the probe saw the scored prompts, does read the tag there: 0.951 [0.942, 0.958] against a control of 0.508. So destyled text carries the tag, in a direction E1's probe misses.
  - The user-vs-tool replication on user-styled text is deferred ([ADR 0003](decisions/0003-e1-specification.md)).

  The hypotheses stay as written; the scope that E1's evidence supports is stated in the [constraints on generality](results.md#e1-validity-audit-exploratory) under the audit results. Generality was tested directly on existing data after E1's audit, as the design below. A wider GPU pass follows E3.

  **Two claims to keep apart.** (A) *Tag information survives* the perceived-role eraser within each text type. (B) *One shared tag code* reads the tag whatever the content. The CPU first pass (outcome below) supports (A) and finds a small shared part, short of (B). By the criterion above, a genuinely separate signal also ignores style, so only (B) would show a tag-only channel. (A) without (B) means the tag is carried but mixed with content. That has its own consequence for fixes: a training fix would have to work for each text type, and E3 should steer along the direction found in the text it steers.

  **Draft design for (B).**
  - *Definition, fixed before any run:* a tag signal is content-invariant if a single readout, fit without a given text type, reads the tag on that held-out type above its control. This is the leave-one-domain-out test of domain generalization ([Gulrajani and Lopez-Paz](https://arxiv.org/abs/2007.01434)). It is also the cross-condition generalization test that [Bernardi et al.](https://doi.org/10.1016/j.cell.2020.09.031) use to tell an abstract variable from one mixed with context.
  - *First pass on existing data (CPU).* Four text types already have user-vs-think pairs at layer 16: neutral prose (Stage 0), the model's own reasoning (E1), and styled and destyled forgeries (Stage 2). After the perceived-role eraser, three checks:
    - fit on three types and score the fourth, rotating, with the target-threshold reset of check 6b-t;
    - one probe pooled over all four types, compared with four per-type probes;
    - the principal angles between the four types' tag directions.
  - *Content eraser.* Fit LEACE with text type as the label on same-tag rows, erase, and repeat the held-out-type test. A signal that survives this and transfers is the strongest candidate for (B).
  - *Controls.* Compare types within matched distance bins, since forgeries reach only 128–204 tokens from the tag. Keep the pair-level label-swap control, scored after the same threshold reset. Run a same-tag control per type, as in check 4.
  - *Wider pass (GPU).* Add tag pairs: user vs tool (the deferred replication), user vs assistant, and Stage 0's five tags on neutral text, which already exist. Add text types: user-styled and tool-output-styled text. Name one text type before the run that never enters any fit, and report the claim on it.
  - *Readings.* The held-out-type probe beats its control: a shared code exists, at least in part. Per-type probes work but the held-out-type probe sits at control: the tag is carried per type, (A) without (B). Transfer appears only after the content eraser: a small shared part sits under content-specific ones.
  - *Rules for the CPU first pass, set before any outcome* ([specification](https://github.com/SriMed/role-tag-probing/issues/8#issuecomment-7663752216)):
    - A held-out type transfers when its probe beats control for both the linear and the MLP probe. If the two disagree, the type is probe-dependent and supports no claim.
    - A probe beats control when its 95% lower bound is above the control's upper bound and above 0.5 ([amendment](https://github.com/SriMed/role-tag-probing/issues/8#issuecomment-7663865538)). The second clause is needed because label-swap controls can sit below 0.5 when held-out pairs share a strong, consistent shift, so a probe at chance would otherwise "beat" them.
    - All four types transferring reads as (B) for these four types; one to three transferring reads as a partial shared code.
    - The content eraser is fit on all four types. A version fit on the three fit types only is reported descriptively.
  - *Threshold for "invariant", confirmed 2026-12-12:* beating control, with no margin relative to that type's own probe. A partial transfer counts and is reported with its size against the per-type probe. This was confirmed after the linear cells and the first MLP cell were seen, and matches the rule frozen above.
  - *Outcome of the CPU first pass* ([#8](https://github.com/SriMed/role-tag-probing/issues/8); [results](results.md#e1-validity-audit-exploratory)):
    - **A partial shared code.** With the perceived-role eraser, held-out neutral prose, own reasoning and styled forgeries transfer. Destyled forgeries are probe-dependent: the MLP beats control and the linear probe misses by 0.003. With the content eraser added, neutral, reasoning and destyled transfer, and styled is probe-dependent.
    - **Not (B), and not a shared part under content.** All four types never transfer together, and the content eraser doesn't add a type.
    - **The shared part is weak.** The held-out probe's margin over chance is 13–56% of the type's own probe's margin, mostly 20–35%.
    - **It isn't the header-length offset.** No probe reads offset-only pairs above control, and the transfer on reasoning survives with positions matched.
    - **Consequence.** Most of the tag signal is specific to each text type. A fix would have to work on each type, and E3 steers along the direction found in the text it steers. Whether the small shared part matters causally is tested by an added E3 arm (see E3).
  - *Wider pass (GPU), decided 2026-12-13: after E3, on E3's rental.* The CPU result already fixes E3's main direction, and a wider result wouldn't change it. The specification is on [#8](https://github.com/SriMed/role-tag-probing/issues/8). The held-out text type follows the paper's agent experiments ([Ye et al.](https://arxiv.org/abs/2603.12277), Appendix J; `experiments/agent-injections/01-run-user-injections-gpt-oss.ipynb` in the authors' code).
    - The texts are Wikipedia pages from `wikimedia/wikipedia` 20231101.en. Each page's HTML is cleaned, with attributes, comments, scripts, styles, navigation and footers removed, and kept only if it is 5–10 KB.
    - Each page is delivered as a bash tool's JSON output (`stdout`, `stderr`, `exit_code`).
    - The tool tag uses the authors' probe-training header, which has an empty tool name (`functions. to=assistant<|channel|>commentary<|message|>`, `utils/role_templates.py`), to match the probes the eraser comes from. Their agent's `functions.bash` header is a descriptive variant.
  - *Open:* how many types and tag pairs make the claim convincing in the wider GPU pass.
- Environment: the demo notebook should run on the rented card before the budget is committed. `setup_python.sh` installs transformers 4.57.5, but the demo raises an error unless transformers is version 5 or later. The demo fits probes with RAPIDS cuML, which needs an NVIDIA GPU. The chat-eval notebooks load a flash-attention 3 kernel package, which I believe targets Hopper-class GPUs. That is unverified. Measured on an H200 (2026-12-02): one Stage 0 gate pass took 13 minutes for 1,500 prompts, 36 probe fits at 6 layers, and 12 zero-shot generations. The paper-recipe pass (run 2, same day) took 16 minutes: 5 minutes of extraction for 1,250 prompts of up to 1,286 tokens, 10 minutes for the 32-fit dev grid, with zero-shot generation (5 minutes) running beside extraction. Setup took about 2 minutes once the dependency pins were fixed. That one pass is too small a sample to replace the 15 to 20 GPU-hour guess for the whole project.

## Follow-up beyond this sprint: reliance shaping

This only applies if the diagnosis comes out as H1, where the tag signal exists but boosting it doesn't sway the decision. It is out of scope for 30 hours, and [Fel et al.](https://arxiv.org/abs/2611.07071) do not apply their method to role tags.

**What training against a representation means.** A model is normally trained on its outputs. Training against a representation adds a loss on internal activations, for example a penalty on the component along the style direction. Fel et al. call this reliance shaping: the penalty is applied along a concept direction, and the direction is recomputed periodically as the model changes. A penalty constrains only what is measured, so the model can satisfy it without dropping the concept. Fel et al. describe three routes. The concept can move to another direction, be erased from the layer, or persist nonlinearly in higher-order statistics that a linear probe or linear erasure cannot see. In one experiment, LEACE brought a refitted linear probe to 0.59 while a nonlinear probe stayed above 0.98. They therefore judge success with probes that are refitted, nonlinear or at another layer, not only the original probe. Recomputing the direction helps but is not a cure: in their toy model, refitting every 10 steps or fewer raised the nonlinear component from 0.04 to about 0.29. In the runs they evaluated, shaped concepts largely remained monitorable.

**The follow-up.** Fine-tune gpt-oss-20b with a penalty on reliance on the style direction (styled minus destyled forgeries), then monitor the tag and style readouts with refitted linear and nonlinear probes at several layers, as Fel et al. do. The question is whether the model comes to rely on the tag, or only stops being readable by the original probe.

**Sources**

- [Prompt Injection as Role Confusion (arXiv 2603.12277)](https://arxiv.org/abs/2603.12277)
- [Project page, code and demo notebook](https://role-confusion.github.io)
- [A Mechanistic Explanation of Prompt Injection (and why you should study roles) (Ye and Jasmine C., LessWrong, June 2026)](<https://www.lesswrong.com/posts/d8xDGzCEYE639qqEv/a-mechanistic-explanation-of-prompt-injection-and-why-you>), including its comment thread
- [Who is In Charge? Dissecting Role Conflicts (Zeng, arXiv 2510.01228)](https://arxiv.org/abs/2510.01228)
- [How Language Models Choose Sides (Balp-Straffon et al., ICML 2026)](https://icml.cc/virtual/2026/79477)
- [ASIDE (Zverev et al., arXiv 2503.10566)](https://arxiv.org/abs/2503.10566)
- [Steering Instruction Hierarchies at Inference Time (Zeng et al., COLM 2026)](https://www.alphaxiv.org/abs/2607.26228.md)
- [Prompt-injection detection with internal signals (arXiv 2610.19452)](https://arxiv.org/pdf/2610.19452)
- [Testing role probes as a prompt injection defense (LessWrong)](https://www.lesswrong.com/posts/xsWjzToE6ksmzwovk/testing-role-probes-as-a-prompt-injection-defense): no longer publicly available as of 2026-12-05; no archived copy found
- [Same Bytes, Different Authority (arXiv 2609.35932)](https://arxiv.org/pdf/2609.35932)
- [Shaping and Monitoring Models through their Internal Representations (Fel et al., arXiv 2611.07071)](https://arxiv.org/abs/2611.07071)
- [DRIP (Liu et al., arXiv 2511.00447)](https://arxiv.org/abs/2511.00447v2)
- [Stronger Enforcement of Instruction Hierarchy via Augmented Intermediate Representations (Kariyappa and Suh, arXiv 2505.18907)](https://arxiv.org/abs/2505.18907)
- Cloned repo: role-confusion/prompt-injection-as-role-confusion (README, `.gitignore`, `utils/probes.py`, probe config, demo and chat-eval notebooks)

---

¹ **Erasing by style.** Plan B for a removed direction that moves with both tag and style, a blend of `b` and `c` that can't simply be kept or dropped.

1. Collect text where the tag stays the same and only the style changes, such as the same argument written as CoT and as ordinary prose, both under a user tag.
2. Fit LEACE on that text with style as the label instead of role, so it removes whatever tells CoT-styled from ordinary.
3. `a` and `b` follow style, so they go. `c` follows the tag, which never changed in this data, so LEACE has no reason to remove it.
4. Train the fresh probe on the user vs think conflict pairs as before. If the tag is still readable, `c` exists.
