# Agent brief: role-tag probing

Research question: under tag/style conflict, does gpt-oss-20b still carry the role tag outside the perceived-role directions, and can that signal sway its compliance decision? Read [docs/protocol.md](docs/protocol.md) in full before doing anything; it is the source of truth for hypotheses (H0/H1/H2), experiments (E1–E3), gates and controls. [docs/faq.md](docs/faq.md) explains the same material for a human reader.

The protocol and FAQ are copies of live Claude Docs (links in [README.md](README.md)). If you change the design, edit `docs/protocol.md` and tell the user so they can sync the live doc.

## Hard rules

- **Stage 0 first.** Reproduce the perceived-role probes with the upstream demo notebook ([role-confusion.github.io](https://role-confusion.github.io)) on gpt-oss-20b before building anything else. If they don't separate tags on held-out neutral text, stop and report.
- **Decisive check gates every E1 result:** after projection, the perceived-role probe must read chance on held-out data *and* the neutral-text positive control must pass. If either fails, fix the erasure (try LEACE) before reading any residual-probe number.
- **Choose layers and the distance cutoff N on a dev split, then freeze them.** Report on held-out data. Label any later choice exploratory.
- **Split by source text;** keep both members of a matched pair in the same fold.
- **Always report both a refitted linear probe and a small MLP probe,** as selectivity over a random-label control. H0 is supported only if both sit at the control baseline; a null never proves the tag is absent.
- **E2 is within style condition only** and never decides H1 vs H2. Only E3 can. Priority is E1 (core), then E3, with E2 optional.
- **Edit and probe at the same activation site.** The upstream probes read the `post_attention_layernorm` output, not the residual stream, and skip tag tokens.
- **Stopping rule:** if a gate fails and can't be fixed within its stage, write it up as a negative or partial result instead of pushing on.
- **Stay on gpt-oss-20b.** Switching models changes the question; ask the user first.

## Gotchas

- Upstream `setup_python.sh` pins transformers 4.57.5, but the demo needs transformers ≥ 5.
- The demo fits probes with RAPIDS cuML (NVIDIA GPU required). Plan on an 80GB card (H100); A100 support for MXFP4 and flash-attention 3 is unverified.
- Forged-CoT generation needs OpenRouter and a Hugging Face login for the gated StrongREJECT set. Never commit keys; use `.env`.
- Terminology: this repo says "perceived-role probe" and "perceived-role directions" for what the paper calls the role probe.

## Repo conventions

- Don't commit data, activations, probe weights, or run outputs (`data/`, `outputs/` are gitignored). Do commit code, notebooks without large outputs, and recorded decisions.
- Record the user's H0/H1/H2 credences before any run; they are the user's own, so ask rather than fill them in.
- Name the advisor only in the README's "advised by" line. The live docs do name them, so strip those mentions when copying a doc into the repo.
- Conventional Commits.
