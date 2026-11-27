# Stage 0 runbook: reproduce the perceived-role probes

Goal, from the [protocol](protocol.md#30-hour-plan): retrain the perceived-role probes with the upstream demo on gpt-oss-20b and confirm they separate tags on held-out neutral text. Everything downstream depends on this gate. Nothing in this stage needs OpenRouter.

## Before you start

- Fill in the Stage 0 forecast in [credences.md](credences.md) before anything runs. The agent's prediction goes in the Stage 0 issue *after* yours, so neither of you sees the other's first. Each prediction states the expected result, the reasoning, and the result that would change course.
- Confirm the gate bar below (`--min-acc`, proposed 0.90). Once the run starts, it's frozen.
- Run the fixture tests for the gate's split, control and bootstrap logic (no GPU needed): `python -m pytest tests`.

**While running:** log in the Stage 0 issue anywhere setup stalled or a result looked fragile, since these are candidates for the next check. If one blocker resists about 30 minutes of debugging, stop and report what was tried and the options, rather than keep debugging alone.

## 1. Rent the box

An H100 80GB. The demo loads a flash-attention 3 kernel, which targets Hopper, and fits probes with RAPIDS cuML, which needs an NVIDIA GPU. Also allow at least 64GB of system RAM, because the gate script keeps six layers of activations for 300 texts × 5 tags in memory, about 25GB plus a copy while converting. Allow at least 100GB of disk for the model and the Hugging Face cache. Mount a persistent volume at `/workspace`.

## 2. Set up

```bash
git clone <this repo> /workspace/role-tag-probing && cd /workspace/role-tag-probing
```

```bash
bash scripts/stage0_setup.sh
```

This clones the upstream repo at a pinned commit into `/workspace/upstream`, runs its `setup_python.sh` with the project path fixed and transformers bumped to v5, and prints the torch, transformers and cuML versions. If the flash-attention wheel or RAPIDS install fails, note the error in the run log before working around it.

## 3. Run the demo notebook as written

This is the faithful reproduction. Run it from the upstream root, because it imports `demo.simple_test_helpers`:

```bash
cd /workspace/upstream && .venv/bin/jupyter nbconvert --to notebook --execute --allow-errors --ExecutePreprocessor.timeout=-1 --output /workspace/role-tag-probing/outputs/stage0/role-probe-demo.executed.ipynb demo/role-probe-demo.ipynb
```

Expected: per-layer test accuracies printed by the probe-training cell. The CoT Forgery cells at the end need an OpenRouter key and will error, which is fine for this stage. Record the printed accuracies.

## 4. Run the gate

```bash
cd /workspace/role-tag-probing && /workspace/upstream/.venv/bin/python scripts/stage0_gate.py --upstream /workspace/upstream --out outputs/stage0
```

[`scripts/stage0_gate.py`](../scripts/stage0_gate.py) repeats the demo's pipeline with three changes:

- **Split by source text.** The demo splits train and test by `prompt_ix`, which is unique per (text, tag) variant, so the same text sits in train under one tag and in test under another. That breaks this repo's split rule. The script splits by source text and also reports the demo's split, so any inflation is visible.
- **Shuffled-label control.** Each sequence gets a random role label, and an identical probe is fit. Selectivity is accuracy minus control accuracy.
- **Bootstrap intervals** over held-out source texts.

It also fits a 5-role probe that adds the tool tag, which the demo leaves out but the replication set (user-styled text under tool tags) needs.

**Gate (set before the run).** At layer 12, the demo's own test layer, with the demo's 4-role probe and the source-text split, the 95% CI lower bound on accuracy is above the shuffled control's upper bound, *and* accuracy is at least `--min-acc`. Chance is 25%. Layer 12 is fixed in advance, so no layer is chosen after seeing results.

Outputs, all gitignored, in `outputs/stage0/`: `gate.json` (verdict, confusion matrix, versions, timing), `probe_accuracy.csv` (every layer, split and control), `probes.pkl`.

## 5. After the run

- Copy the timing from `gate.json` into the protocol's compute estimate. It replaces the 15–20 GPU-hour guess.
- Fill in the forecast's outcome and an update-log entry in [credences.md](credences.md).
- **Pass:** go to Stage 1 (E1). Reuse the fitted probes and test split.
- **Fail:** stop. Compare the demo split with the source-text split, check the token counts per role in `gate.json` (they should be equal), and check the notebook's printed accuracies. If it can't be fixed within the stage, write it up as a negative result, as the protocol's stopping rule says.

## Not covered here

The paper's conflict number (CoT-styled text under user tags still reads about 85% CoTness on gpt-oss-20b) is a natural next check, but it needs the conflict set that E1 builds, so it belongs to Stage 1. When building the matched pairs there, check that content tokens sit at identical absolute positions across the two tags. Header lengths differ by tag, and the demo pads on the left.
