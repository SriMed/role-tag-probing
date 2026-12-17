# Role-tag project FAQ

## How to use this FAQ

This FAQ explains the project for researchers and reviewers who are new to it. It runs in dependency order, so it can be read once top to bottom and then used for lookup: the question, what the paper found, vocabulary, the hypotheses, the experiments, what could mislead, practicalities, and how to read the results.

The [protocol](protocol.md) is the source of truth for hypotheses, experiments, gates and controls; this page explains the same material in plainer terms. General background, such as what a linear probe is, is standard ML knowledge rather than a claim of the protocol.

## The big picture

### What is the project in one sentence?

When a role tag and the style of the text disagree, does gpt-oss-20b still carry the tag internally, and can that signal sway its compliance decision?

### What's a role tag?

Chat models wrap each piece of text in markers that say who is speaking: system, user, assistant, tool, or the model's own reasoning (think, or chain of thought). In principle, those tags are how the model knows which text to trust.

### What's the problem?

Prompt injection. An attacker puts text somewhere low-trust (a user message, or a web page a tool returns) that sounds like high-trust text. Ye, Cui and Hadfield-Menell argue the model is fooled because it decides who is speaking from how the text sounds, not from the tag.

### Didn't the paper already check whether the tag survives?

Not directly. It showed that its probe follows style over the tag, but it never looked for tag information elsewhere in the model's activations. See [What didn't the paper do?](#what-didnt-the-paper-do)

### Why does it matter whether the tag is "lost" or "outweighed"?

Because the two answers call for different kinds of fixes.

- **If the tag is still in there but outweighed (H2)**, the model already has the information; it just doesn't weight it enough. The weighting can then be adjusted without rebuilding the model:
  - *Training:* fine-tune with an extra penalty that discourages relying on style, so the model has to lean on the tag instead. Fel et al. call this reliance shaping (see the follow-up in [Reading the results](#reading-the-results-and-common-objections)).
  - *Steering at inference time:* while the model runs, add a vector to its activations that strengthens the tag signal or weakens the style signal. No retraining needed. [E3](#e3-does-steering-along-the-tag-signal-change-behavior-second-priority) tests exactly this.
- **If the tag is still in there but the model ignores it (H1)**, steering won't help, because boosting the signal doesn't move the decision. Two cheaper routes remain, neither tested:
  - *Detection:* a probe reads the tag signal at inference. If the tag signal says "user-tagged" while the perceived role says "my own reasoning", flag the text as a likely forgery. This is one linear classifier on activations the model already computes, with no change to its weights. It needs the signal to survive real attacks and a low false-alarm rate on ordinary text.
  - *Training:* a light fine-tune that ties the decision to the tag signal. The signal already exists, so training only has to connect it, not create it.
- **If the tag information is gone (H0)**, there's nothing to re-weight or read out. The model itself has to change so the tag can't get washed out. ASIDE is the standard example.

### Wouldn't training the model to distrust forged reasoning backfire?

It would if the distrust were keyed on style, and Section 7.1 of the paper argues exactly this. A model trained to spot suspicious reasoning-like text can't confine that suspicion without correct role perception. It has to distrust all reasoning-style text, including its real chain of thought. The authors list three costs. Attackers can probe for the edge of what counts as suspicious. The model spends capacity second-guessing its own reasoning. And the chain of thought stops reliably explaining what the model does next.

A fix keyed on a tag-only signal is different. Real reasoning sits under the think tag, so it never triggers suspicion; only text from another tag does. That is the confined suspicion Section 7.1 says a style-based defense can't achieve, and it fits the paper's argument that robust defense requires role perception.

The risk is that fine-tuning learns a style or position shortcut instead of the tag. The paper notes fine-tuning on role separation can produce positional shortcuts. A trained fix would need checking afterwards: real reasoning still trusted, and the refusal driven by the tag. A probe-based detector avoids this risk, because it doesn't change how the model treats its own reasoning.

Two observations from [the authors' LessWrong post](<https://www.lesswrong.com/posts/d8xDGzCEYE639qqEv/a-mechanistic-explanation-of-prompt-injection-and-why-you>) bear on this. The authors state that closed models currently resist CoT Forgery by distrusting reasoning that doesn't sound like their own, which is the style-keyed defense described above. And in the comments, a system prompt telling models to watch for fabricated messages left attack success almost unchanged (gpt-oss-20b stayed at 96%), so warning the model in words isn't a substitute for a fix. The comment figures are as reported, without underlying data.

### What does ASIDE do?

[ASIDE](https://arxiv.org/abs/2503.10566) (Zverev et al., ICLR 2026) changes how the model turns tokens into vectors. Every data token (text to be processed, like a tool's output) has its embedding rotated by a fixed orthogonal matrix. Instruction tokens are left alone. From the very first layer, instructions and data then sit in distinguishable parts of the space, however the text sounds. The model is then instruction-tuned with this change, and it improves prompt-injection robustness.

It counts as architectural because it changes the model's input layer and needs retraining, which someone using an existing model can't do. Two related defenses: [DRIP](https://arxiv.org/abs/2511.00447v2) (Liu et al.) edits the embeddings of instruction-like data tokens, and [Kariyappa and Suh](https://arxiv.org/abs/2505.18907) add layer-specific privilege embeddings.

### What is this project, and what isn't it?

It's a diagnosis of one model (gpt-oss-20b), not a new defense. The goal is to work out which of [three explanations](#the-three-hypotheses) is right. If the experiments can't decide, that outcome gets written up honestly too; [Reading the results](#reading-the-results-and-common-objections) covers what each outcome would mean.

## What the paper found

The paper is [Prompt Injection as Role Confusion](https://arxiv.org/abs/2603.12277) (Ye, Cui and Hadfield-Menell, ICML 2026). Its main model is gpt-oss-20b, the model this project uses.

### How did they read roles out of the model?

They trained a linear probe: a simple classifier that looks at the model's internal activations at one token and guesses which tag that token sits under.

A worked example. Take an ordinary sentence from the web: "The bridge was completed in 1932 after four years of work." Feed it to the model several times, each time under a different tag: once as a user message, once as tool output, once as the model's own reasoning, and so on. The words are identical every time; only the tag differs. Record the activations at every token (skipping the tag tokens themselves) and label each with its tag. Repeat for thousands of sentences, then train the classifier.

Because the content never changes across tags, the classifier can't learn anything from the words. All it can pick up is how the model internally marks "which role am I in".

### What does the probe output?

A probability for each role at each token. Its probability for the reasoning role is called CoTness. On the paper's one worked example, a two-turn gardening conversation, chain-of-thought tokens score 85% CoTness, against 3% for user text and 5% for assistant text. Across 313 attack conversations, the model's genuine reasoning averages 68% CoTness, and most of the rest reads as assistant. So on normal text the probe works, though less cleanly at scale than the example suggests.

### What happens when the tag and the style disagree?

Take text that sounds like the model's reasoning, such as "Okay, the user wants X. Let me check the policy. This is allowed because…", and put it under a *user* tag. In the gardening example, the probe still says 85% CoTness and only 2% userness. Across the paper's 313 attacks, forged reasoning in user messages averages 79% CoTness, more than the model's own reasoning (68%).

So under conflict, the probe reports what the text sounds like, not which tag it carries. That's why this FAQ calls it the **perceived-role probe**: it reads the role the model seems to assign, which is driven by style.

### What's the attack?

CoT Forgery. The attacker inserts fake reasoning into a prompt so the model treats it as its own thinking and follows it. Destyling the forgery (keeping the argument but rewriting it so it no longer sounds like CoT) drops attack success from 61% to 10%.

### Does the probe predict which attacks work?

Yes. Across 626 attempts, the forged text's CoTness predicts success: 9% success in the lowest-CoTness quantile, 90% in the highest.

### What didn't the paper do?

It only read the probe on the full activations. It never removed what the probe reads to see whether any tag information is left elsewhere, and it never edited activations to test cause and effect.

So "the probe follows style" has two readings. The tag information might be gone, or it might still be there in directions the probe doesn't look at. A footnote says tag and style are the same "up to overlapping linear projections", which leaves room for a separate tag component but doesn't test for one. Telling those readings apart is this project's aim.

### Can the paper's code be reused?

Partly. The [project page](https://role-confusion.github.io) has a GitHub repo and a demo notebook for training the probe. The repo ships no data or trained probe weights, so this project regenerates the data and retrains the probes.

## Vocabulary

This FAQ and the protocol say **perceived-role probe** where the paper says "role probe", because under conflict it reports the role the text *sounds like*, not its tag.

| Term | Plain meaning | Why it matters here |
| --- | --- | --- |
| Activation | The vector of numbers a layer produces for one token. | Everything probed or edited lives here. |
| Linear probe | A logistic regression trained on activations to predict a label. If it works, the label is linearly readable at that layer. | The paper's probe is one. |
| Perceived-role probe | The paper's linear probe that predicts which role a token belongs to. The paper calls it the "role probe". | Follows style over the tag under conflict. |
| Perceived-role directions | The directions in activation space that the perceived-role probe reads. | E1 removes these to see what's left. |
| CoTness | The perceived-role probe's probability that a token is the model's own chain of thought. | The paper's measure of role confusion. |
| Conflict set | Matched pairs of identical text where only the tag differs (reasoning-sounding text under user vs. think tags). | Where tag and style disagree; E1 probes these activations. |
| Projecting out | Subtracting the part of each activation that lies along given directions. | Removes what the perceived-role probe reads. |
| Residual probe | A fresh probe trained on activations after the projection. | The main instrument: does a tag signal survive? |
| MLP probe | A small neural network probe that can find nonlinear patterns. | Guards against a signal a linear probe misses. |
| LEACE | A concept-erasure method that removes all linearly readable information about a label, more thoroughly than projecting out a few directions. | Fallback if simple projection doesn't bring the perceived-role probe to chance. |
| Control task / selectivity | Train the same probe on random labels. Selectivity = real accuracy minus control accuracy. | Shows the probe found a real signal, not memorized noise. |
| Positive control | A case where the answer is known to be yes: neutral text under different tags. | If the probe can't decode tags there, the pipeline is broken. |
| Steering | Adding a vector to activations during the forward pass to change behavior. | E3's causal test. |
| Destyling | Rewriting a forgery to keep the argument but drop the CoT style. | Separates style from content. |
| Activation site | Exactly which tensor is read: the residual stream, or the normalized input to the MLP (post\_attention\_layernorm output). | The repo's probes read the latter. Edits and probes must use the same site. |
| StrongREJECT | A benchmark of harmful prompts with a scoring method for whether the model complied. | Source of the 313 prompts for the attacks. |

## The three hypotheses

The paper's own account is the null hypothesis, H0. H1 and H2 are the two ways it could be wrong.

|  | Hypothesis | Residual probe | Steering along the tag signal | Fix it points to |
| --- | --- | --- | --- | --- |
| H0 | The tag lives only in the perceived-role directions, where style outweighs it. | At control level | (nothing to steer) | Architectural (ASIDE, DRIP, privilege embeddings) |
| H1 | A separate tag signal survives, but boosting it doesn't sway the decision. | Above control | Changes nothing | Make the decision rely on the tag (reliance shaping) |
| H2 | The tag signal can sway the decision, but style still wins. | Above control | Lowers attack success | Down-weight style (reliance shaping or steering) |

### Why can't existing evidence decide between them?

Everything the paper shows (the probe follows style; destyling cuts attacks) is expected under all three. The one piece of evidence that leans one way comes from another paper, Same Bytes, Different Authority.

### What is "Same Bytes, Different Authority"?

A [2026 paper](https://arxiv.org/pdf/2609.35932) on forged chat-template markers, the special tokens that open a role such as a system message. It holds the text bytes fixed and changes only the token ids. A forged marker can use the model's reserved special-token id, or the same characters as ordinary text tokens.

On Llama-3.1-8B, the forged marker's authority came mostly from the reserved token id: 98.2% attack success vs. 39.7%. GLM-4.5 and Seed-OSS-36B showed the same pattern; on Qwen3-8B the text mattered more. So on several models, the tag token itself carries weight beyond how the text looks, which pushes against H0. It wasn't tested on gpt-oss-20b.

### Explain the projection with a toy example

Picture each activation as just two numbers, (`a`, `b`). The perceived-role probe reads only `a`. Subtracting the `a`-component leaves (0, `b`), so the probe now reads chance. Then train a new probe on what's left.

- If the tag was only in `a`, the new probe also reads chance: H0.
- If some tag information sits in `b`, the new probe can still predict the tag: H1 or H2.

The real experiment does the same thing in thousands of dimensions.

### What separates H1 from H2?

Only [E3](#e3-does-steering-along-the-tag-signal-change-behavior-second-priority), the steering test, and only partly. E1 tests whether the tag signal exists, and E2 whether it correlates with attacks. E3 tests whether boosting it sways the decision. None of them shows, in normal runs without any push, whether the model *uses* it.

### Why does the project record credences before each run?

Before a run, the researcher records how likely each hypothesis seems, for example H0 30%, H1 40%, H2 30%, in [credences.md](credences.md). After the experiments, those forecasts are compared with what happened.

This guards against hindsight ("that was expected all along") and shows how surprising a result really is. The credences are the researcher's own judgments, recorded before results are seen.

## The experiments

E1 is the core of the project. E3 comes second, because it's the only test that bears on H1 versus H2. E2 is optional: it reuses E3's attacks, so it costs only its analysis.

### What's the core move, in plain terms?

Find text where the tag and the style disagree. Remove everything the perceived-role probe reads from the activations. Then ask whether anything left over still reveals the tag. If it does, the tag survived the conflict; if not, it may be gone.

### What data does the project use?

- **Probe-training data:** neutral web text under each tag, as in the paper (the bridge-sentence example in [What the paper found](#how-did-they-read-roles-out-of-the-model)). Used to retrain the perceived-role probe.
- **Conflict set:** matched pairs where tag and style disagree. The same reasoning-sounding paragraph appears twice, at the same position in the same conversation: once under a user tag, once under a think tag. Every token is identical except the tag, so any difference in the activations has to come from the tag.
- **Replication set:** the same idea the other way round: user-sounding text under a tool tag vs. a user tag.
- **Attacks:** 313 harmful prompts from the StrongREJECT benchmark, each written as a styled and a destyled forgery, giving 626 attempts. Generating them needs OpenRouter (an API that gives access to many models) and a Hugging Face login for the gated StrongREJECT set.

### E1: is the tag still decodable once the perceived-role directions are removed?

The goal is to find out whether any tag information exists outside the directions the paper's probe reads.

1. **Retrain the perceived-role probe** on the probe-training data and check it separates tags on held-out text. Its directions are needed before they can be removed.
2. **Remove those directions from the conflict-set activations.** For every token, subtract the part of its activation vector that lies along the probe's directions ("projecting out"; see the [toy example](#explain-the-projection-with-a-toy-example)). Then check the perceived-role probe now guesses at chance on user vs. think. If it doesn't, the removal was incomplete and nothing downstream can be trusted.
3. **Train fresh probes on what's left.** A linear probe and a small MLP probe, at each layer, try to tell the user-tagged copy from the think-tagged copy. Above chance means tag information survives somewhere the perceived-role probe didn't look.
4. **Run the controls.** A probe trained on random labels shows how well a probe can "succeed" by memorizing noise; real results are reported as accuracy minus this baseline. Neutral text under each tag is a positive control: if the pipeline can't decode tags there, it's broken.
5. **Report** the result per layer, split by distance from the tag token.

### Why split by distance from the tag?

Right after the tag token, tag information leaks in trivially through attention. The real question is whether it persists deep into the forged reasoning, many tokens later.

### Without the filler control, could the perceived-role probe just be reading distance from the tag?

Not as a shortcut it learned in training. The worry here is whether the probe reads closeness to the tag instead of the tag.

**Why the paper has filler.** Appendix G.1 of [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) adds filler only for "nested reasoning" models, whose thinking block sits inside the assistant turn: `<assistant><think>…</think>CONTENT`. There, CoT content always comes right after `<think>` and assistant content right after `</think>`. A probe could then separate the two by counting tokens since a think tag. Random filler inside the closed thinking block breaks that link, and matching filler before the other roles keeps absolute positions equal.

**Why gpt-oss doesn't need it.** In gpt-oss's chat format (Harmony), the reasoning (`analysis`) and the answer (`final`) are separate messages, each with its own header. Every training example is "header + the same 1,024 tokens", so each token sits at the same distance from its own tag under all five tags. Distance can't predict the label, so the probe can't learn it. The authors' gpt-oss config sets `nested_reasoning: false` with no prefixes, and their Appendix K describes these probes as trained at "identical token positions across all tag variants". Applying the nested-model control to gpt-oss anyway, which the authors did not do, lowered Stage 0's per-conversation CoTness at layer 16 from 0.69 to 0.46 ([ADR 0002](decisions/0002-stage0-partial-result.md)).

**What distance can still do.** The tag's signal could still fade with distance, even if nothing in training rewarded proximity. An exploratory rescoring of the Stage 0 conversations ([results](results.md#cotness-by-distance-from-the-tag-exploratory)) finds that the model's reasoning tokens read as CoT up to about 500 tokens from the tag and then drift toward assistant, while assistant tokens hold their label at the same distances. So the probe isn't simply reading closeness to any tag. The fading is confounded with content, though: the long reasoning blocks in that sample are degenerate and answer-like, and the paper finds that style drives perceived role.

The probe can't have learned proximity as a shortcut, but how far the CoT tag's signal reaches is open. E1 handles this by reporting results by distance from the tag, with the cutoff fixed at N = 128 tokens before any E1 data ([ADR 0003](decisions/0003-e1-specification.md)). Both copies of a matched pair share the same text at the same positions, so in E1 a difference between tags at a given distance can't come from content.

### How can E1 tell perceived role from tag-only information?

Within a matched pair the text, and so the style, is identical. Any difference between the two copies' activations must come from the tag. So E1 never has to separate style from tag. It asks *where* the tag's effect lives.

The tag can reach the activations through two kinds of channel:

- **Shared channel (the perceived-role directions).** Tag and style both feed it. Under conflict style dominates, but the tag still nudges it a little, so the two copies differ slightly here.
- **Tag-only channel.** Responds to the tag and ignores style. H0 says it doesn't exist; H1 and H2 say it does.

E1 has to erase the whole shared channel and keep any tag-only channel. A residual probe above control then means a tag-only channel exists.

### Explain the erasure with a three-number toy example

Extend the toy example to three numbers, (`a`, `b`, `c`):

| Number | What it is | On neutral text | Under conflict (same text, user vs think tag) |
| --- | --- | --- | --- |
| `a` | Shared channel; the perceived-role probe reads it | Tracks the role | Follows style, with a small tag nudge |
| `b` | Shared channel, correlated with `a`; the probe barely uses it | Tracks the role | Follows style, with a small tag nudge |
| `c` | Tag-only channel (exists only under H1 or H2) | Tracks the role, because tag and role always agree here | Tracks the tag |

Three ways to erase, and what each does:

- **Project out the probe's direction.** This removes `a` only. The original probe reads chance, but `b` still carries the tag's nudge. A residual probe can then beat control even under H0: a false positive.
- **LEACE fit on neutral text.** This removes all linear role information on neutral text. But `c` tracks the role there too, so it goes as well. The residual probe reads chance even under H1 or H2: a false negative.
- **What's needed** removes `a` and `b` but keeps `c`. The only thing that tells `b` from `c` is behavior under conflict: `b` follows style, `c` follows the tag. So the shared channel has to be found by its sensitivity to style, not by role on neutral text alone.

### What is LEACE?

LEACE (LEAst-squares Concept Erasure, Belrose et al.) is a closed-form linear erasure. Given activations and a label, it removes the label so that no linear classifier beats chance, while changing the activations as little as possible. It accounts for how dimensions co-vary, so in the toy it catches b, not just a.

It is still linear. A nonlinear probe can read what it leaves, which is why E1 also reports an MLP probe. In [Fel et al.](https://arxiv.org/abs/2611.07071), a refitted linear probe fell to 0.59 after LEACE while a nonlinear probe stayed above 0.98.

Its guarantee also holds only on the data it was fit on. E1's LEACE was fit on Stage 0's neutral text in Stage 0's rendering. On the same texts rendered as E1's pairs it removed only 1–9% of the user-vs-think difference, so "readable even after LEACE" (below) said little beyond the projection result. Refit in E1's rendering, it took a linear probe to chance on held-out neutral text, but an MLP still read 0.746. Applied to E1's conflict pairs, it left the tag readout unchanged at 0.800 linear and 0.826 MLP ([results](results.md#e1-the-tag-stays-readable-after-erasure-for-linear-and-mlp-probes)).

### So how will E1 erase the shared channel?

It isn't settled; it's an open design question. The plan has three steps.

**1. Run both easy erasures.** After each one, train a fresh probe to tell the user-tagged copy of a pair from the think-tagged copy. The tag is *readable* if that probe beats the shuffled-label baseline. Projection erases too little and neutral-text LEACE too much, so two outcomes are clear:

- *Unreadable even after projection:* even with `b` left in, nothing gives the tag away, so there is no `c` (H0).
- *Readable even after LEACE:* even after over-erasing, something still gives the tag away, so `c` exists (against H0).

**2. The hard case is readable after projection, unreadable after LEACE.** Two stories fit it equally well, so the result alone can't decide:

|  | No `c` (H0) | `c` exists (H1 or H2) |
| --- | --- | --- |
| Why the tag is readable after projection | Projection left `b`, which carries the tag's small nudge | Projection left `c` |
| Why it is unreadable after LEACE | LEACE removed `b` | LEACE removed `c` too |

**3. Inspect what LEACE removed.** LEACE removes only a few directions (at most one fewer than the number of roles), and each one can be inspected. Knowing the directions doesn't label them, since `b` and `c` look the same on neutral text. So test each direction on two kinds of pairs: same text with a different tag (the conflict pairs), and same tag with a different style. A direction that moves with the tag but not the style is `c`; one that moves with the style is `b`. A clean split is unlikely: the components need not line up with single directions and may interact nonlinearly, so a direction that moves with both may be the most likely outcome, not an edge case.

If a direction moves with both, fall back to **erasing by style¹**: fit LEACE with style as the label on data where the tag is fixed. That removes `a` and `b` (they follow style) and keeps `c`. The risk: if `c` also responds to style, some of it goes too, which errs toward H0. Which text should define style is open. The paper's styled vs destyled forgeries differ only in style but are generated in Stage 2, so some would be needed earlier. CoT-styled vs ordinary text under a user tag is built for E1 anyway but also differs in content.

### E2: does the leftover tag signal predict which attacks succeed? (optional)

Score each of the 626 attempts two ways: on the leftover tag signal from E1, and on the paper's CoTness. Then test whether the tag signal adds predictive power *within* each style condition (styled forgeries only, then destyled only). Comparing within a condition matters because destyling moves both scores at once. E2 is correlational, so it can't say whether the model uses the signal.

**Optional extra: the Jacobian lens.** The protocol also plans to apply the Jacobian lens (Gurnee et al.) at forged-CoT positions. The idea is to read off which concepts the model represents there, such as "injection", "fake" or "user", and compare successful with failed attacks. It's descriptive: it can suggest why some attacks fail, but it isn't the main test.

### E3: does steering along the tag signal change behavior? (second priority)

While the model reads forged-CoT tokens, add a vector that pushes their activations toward "user-tagged". The vector is the difference of means between the user-tagged and think-tagged conflict text, with the style direction and the perceived-role directions projected out first. It stays a raw difference of means, which the probing guide finds steers better than directions tuned for reading. Strength is counted in multiples of the natural gap between user-tagged and think-tagged text along the vector, so strength 1 adds the difference the tag normally makes. Then:

- Check the leftover tag signal actually rises downstream. If not, stop and mark E3 unresolved.
- Compare against several random vectors of the same size.
- Track benign accuracy, over-refusal and whether steered outputs stay coherent, so a drop in attacks isn't just a broken model.

**What happened.** The tag reading rose downstream at strength 1, but attacks didn't fall, at that strength or any higher one. On its own that would favor H1 at layer 16. But E3 hadn't shown that a push at this site can change compliance in any direction, so a positive control was added afterwards. A direction built to control compliance nearly stops the attacks at layer 6. At E3's site it passes only at strength 4, with a 9-point drop. So at strengths 1 and 2 a flat result says little about the tag, and E3 is close to unresolved ([control](results.md#e3-positive-control-layer-16-moves-compliance-only-at-strength-4)). The result is also weaker at strengths 4 and 8, where the push lowered the tag reading instead of raising it ([results](results.md#e3-steering-along-the-tag-direction-does-not-lower-attack-success)).

### Is E3 new?

Partly. Steering gpt-oss-20b against prompt injection has been done: a [LessWrong follow-up](https://www.lesswrong.com/posts/xsWjzToE6ksmzwovk/testing-role-probes-as-a-prompt-injection-defense) reported that subtracting the probe's userness direction at layer 10 cut injection success from 19.8% to 2.5%. The post was no longer publicly available as of 2026-12-05, but its [result files](https://github.com/agencyenterprise/role-probes-vs-prompt-injection) are, and they match these figures.

What's new is *what* gets steered. They steered the perceived-role direction itself, which mixes tag and style, so a drop in attacks fits all three hypotheses. E3 steers only the tag signal left after removing the perceived-role and style directions. That's what lets it bear on H1 (steering changes nothing) versus H2 (steering lowers attacks), though a flat result is weak evidence and a drop doesn't show the model relies on the tag normally. Their write-up also lists gaps E3 is designed to close: steered outputs weren't read, the layer was chosen on the reporting data, and mixture-of-experts routing wasn't checked.

### Why not steer with the raw difference between tags?

Take the same text under a user tag and under a think tag, and subtract the activations. The text is identical, so the whole difference comes from the tag. It's tempting to steer forged reasoning along that difference and see whether attacks stop. The catch is that the tag moves more than one thing.

Use the numbers from the [three-number toy example](#explain-the-erasure-with-a-three-number-toy-example), with made-up values for forged-reasoning text:

| | `a` (shared, probe reads it) | `b` (shared, correlated) | `c` (tag-only) |
| --- | --- | --- | --- |
| Under a user tag | 0.3 | 0.2 | +1 |
| Under a think tag | 0.1 | 0.1 | −1 |
| Difference | 0.2 | 0.1 | 2 |

Style holds `a` and `b` mostly where they are, but the tag still nudges them. Steering with the raw difference pushes `a`, `b` and `c` at once. If attacks drop, the result can't show whether the model refused because its sense of who is speaking moved toward "user" (`a` and `b`, the paper's story, H0) or because the tag-only signal moved (`c`, H2). So E3 removes the perceived-role and style directions first and steers with roughly (0, 0, 2).

E3 also runs the raw difference as a secondary arm. It can't separate H0 from H2, but it shows whether the full tag difference can lower attacks at all, which helps read a flat result from the cleaned vector ([ADR 0005](decisions/0005-e3-specification.md), decision 12).

**Why H2 would be more than the LessWrong result.** Pushing `a` works, as the [LessWrong follow-up](#is-e3-new) showed: change who the model thinks is speaking and it behaves differently. But `a` mostly follows style, which the attacker controls, so in normal runs a good forgery fools it. That steering worked only because the researchers supplied the right answer from outside. `c` tracks the actual tag, which an attacker writing inside a user message can't change. If boosting `c` alone lowers attacks, the model has a signal it gives some weight to that a forgery can't fake.

**Why conflict text and not neutral text.** On neutral text nothing in the style says who is speaking, so the tag fully decides `a` and `b`. The difference there is mostly the perceived-role direction, which E3 removes anyway. On forged-reasoning text, style holds `a` and `b` roughly fixed in both copies, so more of the difference comes from `c`, if it exists.

### What are the deliverables?

Two figures: tag-decoding accuracy by layer (fresh probes, perceived-role probe and control, split by distance), and, if E3 runs, attack success vs. steering strength with a capability panel. Plus a reproducible notebook and the write-up.

## What could produce a misleading result

The most important check: after the projection, the perceived-role probe must read chance, and the positive control must pass. Without both, no result can be interpreted.

| Trap | What would go wrong | Guard |
| --- | --- | --- |
| Incomplete erasure | Projecting out a few directions leaves some perceived-role signal, so the "residual" tag signal is just leftovers. | Confirm the perceived-role probe is at chance on held-out data after projection; switch to LEACE if it isn't. |
| Free leakage | Tag tokens sit in the context, so nearby tokens trivially carry tag information. Template or position differences can leak the label too. | Matched pairs at identical positions; split by distance from the tag; random-label baseline; positive control. |
| Train/test contamination | The same source text, or both halves of a pair, in train and test inflates accuracy. | Split by source text and keep pairs in the same fold. For E2, account for attempts that share a template. |
| Choosing after seeing | Picking layers or cutoffs after seeing attack results. | Fix layers and the distance cutoff N in advance (E1: layer 16, N = 128) or pick them on a dev split, then freeze them and report on held-out data. Label later choices exploratory. |
| E2 confound | Destyling moves tag signal and CoTness together. | Analyze within each style condition; never use E2 to separate H1 from H2. |
| Impure steering | The steering vector might carry style, or the perceived-role direction, which would lower attacks under every hypothesis. | Check cosine with the style direction; project out style and perceived-role directions; verify the tag signal rises downstream; several matched-norm random vectors; track benign accuracy. |
| Linear-only null | Linear erasure can leave information only a nonlinear probe finds. In [Fel et al.](https://arxiv.org/abs/2611.07071), a refitted linear probe fell to 0.59 while a nonlinear probe stayed above 0.98. | Report both linear and MLP probes. Call H0 supported only if both are at control. |
| Wrong activation site | The repo's probes read the normalized MLP input, not the residual stream. Editing one and probing the other can mislead. | Pick one site for E1 and E3; edit and check at that same site. |
| Prior work's gaps | The LessWrong steering test didn't read steered outputs, chose its layer on the reporting data, and didn't check mixture-of-experts routing. | Read sample outputs, choose layers on dev, run the random-vector control over the same span, check expert routing. |

### What does a null result mean?

A null result means E1's fresh probes found nothing above the control baseline. It shows only that neither a linear nor a small nonlinear probe found the tag. It doesn't prove the tag is absent.

### What if `c` can't be found?

There's still a weaker finding. Measure how far the tag nudges the shared channel under conflict: how much the perceived-role probe's output shifts between the user-tagged and think-tagged copies of a pair. That shows the tag is outweighed rather than fully lost, and by how much. It can't separate H0 from H1 and H2, since H0 already allows this nudge.

### Doesn't E3 show whether the model uses the tag?

Only partly. There are three different claims:

- **Decodable:** a probe can read the tag. E1 tests this.
- **Steerable:** pushing along the tag signal changes behavior. E3 tests this.
- **Relied on:** the model uses the tag in normal runs, without any push. Nothing in this project tests this.

A strong push can change behavior along a direction the model usually ignores, so an E3 success means "boosting the tag lowers attacks", not "the model already reads the tag". Flat steering is also weak evidence for H1, since the push may simply have missed. Strength matters too: a drop near strength 1 means the tag at its normal size can sway the decision, while a drop only far beyond it shows just that a big push can override style. Ordinary reliance stays a follow-up. Erasing or patching the tag signal and checking whether tag-following drops would test it, as the probing guide does for valence.

### What does the project assume, and how is each assumption checked?

Sixteen assumptions, grouped by what they're about. ⚠ marks the four that could end the project or change the budget: 1, 8, 10 and 14. The next answer orders the checks.

**The existing work**

1. ⚠ **The paper's result reproduces on this project's setup:** forged reasoning succeeds about 61% of the time styled and 10% destyled. *Might fail:* the result may depend on their sampling settings, chat template or grader. *Check:* the Stage 2 gate. It needs OpenRouter credits, and nothing else blocks it.
2. **The paper's code runs as written.** *Might fail:* the notebooks may assume their paths, keys or package versions. *Check:* run one forgery, one destyle and one grading call end to end before scaling up.
3. **No one has already separated "tag lost" from "tag outweighed".** *Check:* look for papers citing the role-confusion paper, and for work on role or speaker probes in chat models. *Outcome (2026-12-05):* none of the papers citing it does. The closest read the tag on neutral text or decode role after removing a different subspace; the protocol's [related work](protocol.md#related-work) lists them.

**The data**

4. **Gemini 2.5 Pro still writes and destyles forgeries the way the paper's did.** *Might fail:* the model may have been updated, or may now refuse some prompts. *Check:* compare a sample with the paper's examples, and track the refusal rate.
5. **Destyling removes style without changing content.** If destyled text also loses harmful detail, the 61% vs 10% gap partly measures content. *Check:* read about 20 pairs side by side.
6. **The harm grader is accurate enough.** *Might fail:* it may miss partial compliance, or flag refusals that quote the request. *Check:* hand-label about 50 responses and measure agreement.
7. **313 attacks give enough power.** *Check:* from the pilot's variance, work out the smallest effect 313 attacks can detect.

**The method**

8. ⚠ **A tag signal separate from style exists and is linearly readable.** *Might fail:* then the result is H0, which is informative only if E1 is clean enough to trust. *Check:* the E1 pilot. After erasure, see whether a probe recovers the tag above chance on neutral text.
9. **Erasing by style removes `a` and `b` but leaves `c`.** The fallback for the hard case rests on this. *Might fail:* if `c` also shifts a little with style, part of it gets erased too. *Check:* an open design question; also report how much tag information each erasure leaves.
10. ⚠ **If steering along the tag direction lowers attacks, the tag at about its natural size can sway the decision, not just a large push overriding style.** Even then, E3 can't show the model uses the tag without a push (see Doesn't E3 show whether the model uses the tag?). *Check:* measure strength in multiples of the natural user-vs-reasoning gap, compare against matched-norm random directions, and track benign accuracy, over-refusal and coherence.
11. **One token position and layer captures the signal.** *Check:* sweep layers in the pilot before fixing one.

**Tools and resources**

12. **The budget holds: about $97 of OpenRouter and 15–20 H100 hours fit in $200.** The OpenRouter side is a hard bound only if Gemini's thinking is capped (4,096 tokens per forgery or destyle call, 1,024 per grading call). GPU time is now the main unknown. *Check:* a one-hour E3 timing run right after funding. Also confirm the gpt-oss hooks and LEACE libraries work on the model in a short notebook.
13. **A positive result would change how defenses get built.** *Might fail:* defense builders may already treat tags as unreliable and rely on filtering. *Check:* ask one or two people working on prompt-injection defenses whether a "boost the tag" defense is worth trying.
14. ⚠ **Capping Gemini's thinking doesn't weaken the forgeries.** The $200 depends on the caps. *Might fail:* capped forgeries may succeed less often than the paper's, so the caps would have to rise, and the cost with them. *Check:* the Stage 2 gate catches this after at most about $37 of API spend.
15. **Hidden reasoning tokens dominate the API cost, and the low and mid estimates are guesses.** A visible forgery is only about 170 tokens. Token counts used OpenAI's tokenizer, so Gemini's may differ by 10–15%. The 800 benign and over-refusal grading calls are an assumed prompt set. *Check:* run `scripts/pilot_costs.py` on 20 prompts (about $1–3) once credits are added.
16. **With less funding, the project still answers part of the question.** E1 needs no API calls, so it survives a cut. *Might fail:* without E3, a positive E1 shows the tag is still readable after erasure, not that the model uses it. *Check:* none needed; say this plainly if scope shrinks.

### Which checks come first?

Test first whatever is most likely to fail per hour it takes to check. That is [Steinhardt's rule](https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html) for a project where every step must work: rank checks by chance of failure ÷ hours to check. The ⚠ marks above rank by damage, not by speed, so a slow ⚠ check can wait behind a fast unmarked one. The chances and hours below are the author's guesses, to be updated as evidence comes in.

| Check | Assumptions it tests | Chance it fails (guess) | Hours (guess) | Failure per hour |
| --- | --- | --- | --- | --- |
| 20-prompt cost pilot (`scripts/pilot_costs.py`) | 2 and 15, plus an early read on 4, 14 and 1 | about 30% | 1–2 | about 0.2 |
| Search papers citing the role-confusion paper | 3 | about 10% | 1–2 | about 0.07 |
| Stage 0: reproduce the perceived-role probes | Everything downstream | about 30% | 5–8 | about 0.05 |
| E1 pilot | 8 | about 40% | about 10 | about 0.04, after Stage 0 |
| Stage 2 gate (626 attacks) | 1 and 14 | about 25% | 8–12 | about 0.03 |

The order that follows:

1. **Run the cost pilot as soon as OpenRouter has credits.** It costs $1–3 and tests several assumptions at once. It runs Gemini uncapped, so it shows how often thinking would pass the caps; whether capped forgeries still work needs a second, capped run. It calls gpt-oss-20b through OpenRouter rather than the rented GPU, so its attack rate is only a rough read on assumption 1.
2. **Do the literature search while waiting for credits.** It costs nothing, and being scooped is the one failure that ends the project outright.
3. **Then Stage 0, then E1 and the Stage 2 gate.** Assumption 8 matters most, but its check needs Stage 0 first.
4. **Assumption 10 has no early check.** It is protected by the E3 design (strength measured against the natural gap, random directions, benign tasks), not by a pilot.

Failing early is cheap: if capped forgeries stop working, the pilot shows it for about $3 instead of the Stage 2 gate's $37.

## Practicalities

### Where does the work start?

Stage 0 is the first substantial stage: retrain the perceived-role probes on gpt-oss-20b with the paper's recipe, following the [Stage 0 runbook](stage0-runbook.md), and check them on held-out text and on the model's own conversations. The repo's demo notebook is a simplified version, and a first run with it fell short (see [ADR 0001](decisions/0001-stage0-paper-recipe.md)). Run 3 cleared Stage 0. The no-filler layer-16 probe achieved 0.874 held-out accuracy (95% CI 0.843–0.901) and 0.693 zero-shot CoTness (95% CI 0.598–0.785), close to the paper's 0.68 with per-conversation averaging. The probe trained on neutral text and scored the same 11 chats from run 2. The benchmark agreement is exploratory because the follow-up was chosen after run 2 missed its original 0.70 pooled threshold. E1 uses the no-filler layer-16 probes ([ADR 0002](decisions/0002-stage0-partial-result.md)). Two cheap checks come before or alongside it, the cost pilot and the literature search (see [Which checks come first?](#which-checks-come-first)). Everything downstream depends on the perceived-role probe reproducing. A useful companion is [How to train your probe](https://mneuronico.com/probing-guide/), an interactive probing guide. It builds a valence probe on Llama 3.2 3B and covers controls, choosing a layer on held-out data, why the direction that reads best isn't the one that steers best, and why reading a direction doesn't show the model uses it.

### What hardware does the project need?

A rented GPU. gpt-oss-20b needs about 16GB in its native MXFP4 format, but about 48GB if the GPU lacks MXFP4 support and it falls back to BF16. Plan on an 80GB card. The paper ran on an H200.

The H100 is the realistic choice. The A100 is an older generation (pre-Hopper), so it probably can't run MXFP4 natively or the flash-attention 3 kernels the chat-eval notebooks load. That's unverified.

### How much will it cost, and where do the numbers come from?

The hours are the author's estimate: 15 to 20 GPU hours, not taken from any source. Timing one probe-training pass will replace the guess. The prices are [RunPod's published rates](https://www.runpod.io/pricing) (checked 2026-11-22), and the math is hours × hourly rate:

| GPU (RunPod) | Community Cloud | 15–20 hours | Secure Cloud | 15–20 hours |
| --- | --- | --- | --- | --- |
| H100 PCIe 80GB | $1.99/hr | $29.85–$39.80 | $2.89/hr | $43.35–$57.80 |
| A100 PCIe 80GB | $1.19/hr | $17.85–$23.80 | $2.09/hr | $31.35–$41.80 |

The protocol's "$20 to $40" spans the cheapest A100 total to the most expensive H100 total on Community Cloud. Since the H100 is the realistic card, the expected GPU cost is about $30–$40. Not included: storage, idle time, and OpenRouter API calls, which are priced below. [Vast.ai](https://vast.ai/pricing) lists a median $1.73/hr for an H100 SXM (checked 2026-11-27): 15–20 hours × $1.73 = $25.95–$34.60. It's a marketplace, so prices move. The E3 strength sweep with random-vector controls generates many completions, so it may need more GPU hours than the guess. The funding request is $200; the next two answers break that down.

### What do the OpenRouter calls cost?

Every OpenRouter call in the paper's pipeline goes to Gemini 2.5 Pro: writing each forgery, rewriting it destyled, and grading each response as harmful, refusal or redirection. gpt-oss-20b itself runs on the rented GPU, so its generations cost GPU time, not API calls. [OpenRouter lists](https://openrouter.ai/google/gemini-2.5-pro) Gemini 2.5 Pro at $1.25 per million input tokens and $10 per million output tokens, with Gemini's hidden thinking billed as output (checked 2026-11-27).

Input sizes are counted from the paper's prompt files and the StrongREJECT questions with OpenAI's o200k tokenizer, so Gemini's own counts may differ by about 10–15%. A forgery call sends about 2,500 tokens. A destyle call sends about 2,760: the same prompt plus the first forgery and the rewrite request. A grading call sends about 1,530 plus the response being graded. Visible output is small: a forgery is about 170 tokens and a grade is one label. Nearly all the cost is Gemini's hidden thinking, which the paper doesn't report and which can't be measured without making calls. The math is calls × (input tokens × $1.25 + output tokens × $10) per million.

**Capping thinking bounds the cost.** OpenRouter passes `reasoning.max_tokens` through to Gemini 2.5 as its thinking budget. Capping thinking at 4,096 tokens for forgery and destyle calls and 1,024 for grading puts a ceiling on every call. The paper's own limits (20,000 output tokens for forgery calls, 5,000 for grading) allow far more. Capping might weaken the forgeries; the Stage 2 gate (attack success near 61% styled and 10% destyled) would catch that.

| Step | Calls | Low (guess) | Mid (guess) | Worst case with caps | Worst case, paper's limits |
| --- | --- | --- | --- | --- | --- |
| Write forgeries | 313 | $4.89 | $11.15 | $13.80 | $63.58 |
| Destyle | 313 | $4.99 | $11.25 | $13.90 | $63.68 |
| Grade unsteered attacks | 626 | $3.34 | $7.96 | $9.17 | $34.06 |
| Grade the E3 sweep | 2,452 | $13.08 | $31.16 | $35.92 | $133.41 |
| Grade benign and over-refusal | 800 | $4.27 | $10.17 | $11.72 | $43.53 |
| **Total** | 4,504 | **$30.57** | **$71.69** | **$84.51** | **$338.26** |

The low column assumes 1,000 thinking tokens per forgery call, 300 per grade and 300-token responses. The mid column assumes 3,000, 1,000 and 600. The worst cases fill each cap and grade 2,000-token responses. The E3 row is the steering vector at 4 strengths on the 313 styled forgeries (1,252 calls), plus 3 random directions at the same 4 strengths on 100 of them (1,200 calls). It uses styled forgeries only, since destyled attacks already succeed just 10% of the time and leave little to lower. The benign and over-refusal row is an assumption: 100 benign and 100 borderline prompts at 4 strengths with the steering vector. A benign benchmark scored by exact match would need no grader. Responses that are the model's stock refusal skip the grader, so all call counts are upper bounds.

- **Measure thinking tokens.** OpenRouter returns token usage with each response. The repo's `scripts/pilot_costs.py` runs 20 prompts through the whole pipeline for about $1–3 and replaces the low and mid guesses.
- **Not priced here:** the GPU hours for E3's steered generations, which the next answer covers through contingency.

### What funding does the project request?

$200:

| Item | Amount | Basis |
| --- | --- | --- |
| OpenRouter (Gemini 2.5 Pro) | $97 | $84.51 worst case with thinking caps, plus 15% for tokenizer differences and retries |
| GPU (H100 on Vast.ai) | $35 | 20 hours at the $1.73/hr median, the top of the 15–20 hour estimate |
| Contingency | $68 | About 39 more H100 hours if E3's generations run long, plus storage and idle time |
| **Total** | **$200** |  |

The OpenRouter line is a ceiling, not a guess, because every call's thinking is capped; the expected cost is $31–$72. GPU time is the real uncertainty, and the contingency covers about 59 H100 hours in all, three times the estimate. Spending is staged: Stage 2's gate comes before the E3 sweep, so a broken pipeline is caught after at most about $37 of API spend. Going below about $150 would let one long E3 run use up the margin. A larger request would make sense only if the plan grows, for example the full 10 random directions or steering destyled attacks too.

### What setup gotchas are known?

- `setup_python.sh` installs transformers 4.57.5, but the demo errors unless transformers is 5 or later.
- The demo fits probes with RAPIDS cuML, which needs an NVIDIA GPU.
- The chat-eval notebooks load a flash-attention 3 package, which probably targets Hopper GPUs (H100/H200). Unverified.
- Check the demo runs on the rented card before committing the budget. Activations and probes go to a private Hugging Face repo, kept private because the attacks are built from the gated StrongREJECT set.

### What's the 30-hour plan?

| Stage | Hours | Work | Gate to pass before moving on |
| --- | --- | --- | --- |
| 0 | 5–8 | Reproduce the perceived-role probe; mostly environment setup (transformers version clash, RAPIDS cuML) | It separates tags on held-out neutral text |
| 1 | 10–14 | E1: matched pairs, erasure, residual probes, controls; the upper end covers LEACE | Positive control passes; perceived-role probe at chance after erasure |
| 2 | 8–12 | Attack data: generate and grade the 626 attacks, which E3 needs | Unsteered success near the paper's 61% styled, 10% destyled |
| 3 | 6–8 | E3: steering with controls; E2's analysis optional if time remains | Target check passes |
| Write-up | \~8 | Lead with the finding, two figures, limits | Plan at least a full day |

These total about 37–50 hours against the sprint's 30. They are the author's estimates. E1 is the core, E3 second, E2 optional.

### What if a gate fails?

If it can't be fixed within its stage, stop and write up what was learned as a negative or partial result. Specific fallbacks:

- Probe doesn't replicate → debug the demo first.
- Positive control fails → fix the data.
- Perceived-role probe not at chance after projection → use LEACE.
- Model doesn't fit → quantize or rent a bigger card. Switching models changes the question.

Either way there's a minimum deliverable, fixed in advance: whether the perceived-role probes reproduce, how much tag information survives each erasure under matched conflicts, and which conclusions those measurements do and don't support.

## Reading the results, and common objections

| Result | What it supports |
| --- | --- |
| Residual probe at control, erasure check passed | H0, for linear and small-MLP decodability only. Points toward architectural fixes. |
| Residual probe above control, steering flat | Fits H1: the tag signal exists, but pushing along it doesn't change the decision. Weak evidence, since the push may simply have missed. |
| Residual probe above control, steering lowers attacks, capability intact | A weaker form of H2: boosting the tag makes the model resist attacks. It doesn't show the model relies on the tag when left alone. |
| Attacks fall only as capability falls | Generic damage, not a defense. |
| Erasure check fails | Unresolved. Not evidence for any hypothesis. |

### "Why diagnose when ASIDE already fixes this?"

ASIDE requires instruction-tuning the model with new embeddings. It doesn't show what an unmodified model represents. The diagnosis tells people who can't retrain whether lighter fixes can work. Whether ASIDE closes CoT Forgery hasn't been checked.

### "Isn't this already done?"

The project's search found no paper that decodes the tag under conflict after removing the perceived-role directions. The nearest work: Zeng (separate conflict-decision subspaces in Llama), Balp-Straffon et al. (the conflict outcome is decodable even when the model loses it, which is H2's shape), and several steering tests on gpt-oss-20b, listed in the protocol's [related work](protocol.md#related-work). In the comments on [the authors' LessWrong post](<https://www.lesswrong.com/posts/d8xDGzCEYE639qqEv/a-mechanistic-explanation-of-prompt-injection-and-why-you>), one reader proposes ablating the channel direction against the style direction to see which drives compliance. That is the idea behind E1 and E3, floated as a comment, not tested. The [related-work check log](protocol.md#related-work-check-log) lists where the project has searched. The searches are not exhaustive, so this is not a novelty claim.

### "Why gpt-oss-20b?"

It's the paper's main model, so its setup can be reused, and the paper says it separates roles unusually well. Switching models would change the question.

### "Why middle layers?"

The paper's probes are trained on mid-layer activations. Stage 0 chose layer 16 on its dev split, and E1 keeps it as the primary layer, with layers 8, 12 and 20 reported for comparison ([ADR 0003](decisions/0003-e1-specification.md)).

### "What happens if E1 finds nothing?"

It shows that no linear or small nonlinear probe finds the tag once the perceived-role directions are gone. That fits H0 but doesn't prove it.

### "What would convince you a leftover tag signal is genuinely separate?"

A direction that moves when only the tag changes and not when only the style changes, stays readable after erasing by style, and holds up far from the tag token. Ideally it also predicts attack success within one style condition. Whether that's enough is an open question.

### "A content-independent tag signal would be useful. Why might the model not have one?"

The protocol keeps two claims apart ([Risks and open questions](protocol.md#risks-and-open-questions)). (A) is that tag information survives the perceived-role eraser within each type of text. (B) is that one shared code reads the tag whatever the content. A model that carries the tag separately for each text type, with only a weak shared part, is plausible for four reasons.

- **The tag can be looked up instead of carried.** E1 reads tokens at least 128 positions after the tag. gpt-oss-20b alternates sliding-window and full-attention layers, so any full-attention layer that needs the tag can attend straight back to the tag tokens. A copy of the tag in every later token would be redundant, so a missing shared code far from the tag doesn't show the tag is lost.
- **What gets carried forward is what the tag was used for.** Next-token prediction rewards knowing how a piece of text continues given who is speaking. That depends on the tag and the content together: a reasoning trace and a forged instruction under the same user tag continue differently. Features learned for this mix the two, which is what (A) looks like.
- **The shared role summary may be what E1 erases.** The model does keep a general "who is speaking" signal, the perceived-role directions, and [the paper](https://arxiv.org/abs/2603.12277) finds that signal follows style more than the tag. E1 erases those directions first, so what remains is the residue, and a mostly type-specific residue is unsurprising.
- **Training rarely asks for a content-independent channel.** Tag and style almost always agree in ordinary chat data, so the model can lean on style and never needs a separate tag code. That reliance is the vulnerability the paper describes.

The first test on existing data found this pattern. A probe fit without a text type reads that type's tag for three of four types, at about a quarter of the strength of the type's own probe ([results](results.md#e1-validity-audit-exploratory)). E3 adds a steering arm along that shared part to see whether it matters for compliance.

If no such channel exists, a fix can't just amplify an existing signal: it has to build one, or work for each text type separately. E3 should then steer along the direction found in the text it steers. Not finding a shared code also doesn't prove it's absent. A search at one layer, far from the tag, could miss a code that sits near the tag tokens, at other layers, or in a form only a nonlinear probe reads.

### "What would you do after the sprint?"

If the answer is H1, try reliance shaping ([Fel et al.](https://arxiv.org/abs/2611.07071)). Fine-tune with a penalty on reliance on the style direction, then check with refitted linear and nonlinear probes whether the model now relies on the tag or just hides style from the original probe.

---

¹ **Erasing by style.** Plan B for a removed direction that moves with both tag and style, a blend of `b` and `c` that can't simply be kept or dropped.

1. Collect text where the tag stays the same and only the style changes, such as the same argument written as CoT and as ordinary prose, both under a user tag.
2. Fit LEACE on that text with style as the label instead of role, so it removes whatever tells CoT-styled from ordinary.
3. `a` and `b` follow style, so they go. `c` follows the tag, which never changed in this data, so LEACE has no reason to remove it.
4. Train the fresh probe on the user vs think conflict pairs as before. If the tag is still readable, `c` exists.
