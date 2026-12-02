# Stage 0 runbook: reproduce the perceived-role probes

Goal, from the [protocol](protocol.md#30-hour-plan): retrain the perceived-role probes with the upstream demo on gpt-oss-20b and confirm they separate tags on held-out neutral text. Everything downstream depends on this gate. Nothing in this stage needs OpenRouter.

## Before you start

- Fill in the Stage 0 forecast in [credences.md](credences.md) before anything runs. The agent's prediction goes in the Stage 0 issue *after* yours, so neither of you sees the other's first. Each prediction states the expected result, the reasoning, and the result that would change course.
- The gate rule below is frozen once the run starts.
- Run the fixture tests for the gate's split, control and bootstrap logic (no GPU needed): `python -m pytest tests`.

**While running:** log in the Stage 0 issue anywhere setup stalled or a result looked fragile, since these are candidates for the next check. If one blocker resists about 30 minutes of debugging, stop and report what was tried and the options, rather than keep debugging alone.

## 1. Rent the box

A Hopper-class NVIDIA card (H100 or H200). The demo loads a flash-attention 3 kernel, which targets Hopper, and fits probes with RAPIDS cuML, which needs an NVIDIA GPU. So don't substitute an A100 (older generation), an RTX PRO 6000 (newer Blackwell generation) or AMD cards (MI300X and similar), even when they're cheaper or available. Also allow at least 64GB of system RAM, because the gate script keeps six layers of activations for 300 texts × 5 tags in memory, about 25GB plus a copy while converting.

**On RunPod.** These steps use [RunPod](https://www.runpod.io/pricing): it bills by the second, its template gives a `/workspace` volume, JupyterLab and a browser terminal, and `stage0_setup.sh` assumes that layout. Vast.ai is cheaper but is a marketplace of individual hosts, so you have to vet each machine yourself.

1. Add about $25 of credit. Stage 0 needs well under one GPU hour. Run 1 on 2026-12-02 took 44 minutes of pod time in total, about $2.60 on an H200: setup took about 2 minutes once the pins in `stage0_setup.sh` were in place, and one gate pass took 13 minutes. The rest was debugging and a diagnostic.
2. **Pods → Deploy**, then choose the **PyTorch** template (2.8.0 with CUDA 12.8 when written). The setup script builds its own environment, so the template's torch version doesn't matter.
3. Pick the GPU. Search `H100`, open the **Available** tab, and allow Community Cloud in **Filter**. Take the first available card, in this order:

   | Card | Community | Secure | Note |
   | --- | --- | --- | --- |
   | H100 PCIe | $1.99/hr | $2.89/hr | First choice |
   | H100 NVL | $2.59/hr | $3.19/hr | 94GB VRAM, same chip family |
   | H100 SXM | $2.69/hr | $4.39/hr | |
   | H200 SXM | $3.59/hr | $5.29/hr | Last resort; the paper's card. Run 1 used Community at $3.59/hr on 2026-12-02 |

   Prices are from RunPod's pricing page and deploy screen, checked 2026-12-01. Check the card lists at least 64GB of RAM. If no Hopper card is free, wait and check back; capacity moves within hours.
4. Expand **Storage**:
   - **Container disk:** 50GB, because the installs are large.
   - **Volume disk:** 60GB, mounted at `/workspace`. Stage 0 stores about 25–35GB there: 13.8GB of gpt-oss-20b weights, about 10–20GB of Python environment (estimated), and a few MB of outputs.
   - Leave **Network volume** off. It ties the pod to one data center, which makes a free H100 harder to find.
5. Deploy. When the pod shows **Running**, **Connect → JupyterLab**.

**With the RunPod Claude Code plugin** (`runpod@runpod`, signed in through `/mcp`), the agent can do steps 1–5 itself: create the pod with a CUDA floor of 12.8, push the repo (about 50KB) and run commands through `exec-pod`, and terminate the pod. `exec-pod` waits at most 25 seconds per call, so start long steps with `nohup … > log 2>&1 &` and poll the log. Capacity filtered to exactly CUDA 12.8 can read "Out" while hosts with newer drivers (13.x) have stock; those run the 12.8 template fine. The agent asks before every create or terminate.

Lessons from run 1 when the agent drives the pod:

- **Move files with `runpodctl send` and `runpodctl receive`, not `exec-pod`.** `exec-pod` limits each argument to 4,096 characters, so pushing code through it meant chunking base64. `runpodctl` is preinstalled on RunPod pods and installs on a Mac with `brew install runpod/runpodctl/runpodctl`. Start `nohup runpodctl send FILE > send.log 2>&1 &` on the sending side, read the one-time code from the log, then run `runpodctl receive CODE` on the other side. It works in both directions and moved 859 kB in seconds. Check the archive's checksum on both ends.
- **Record a PID file for every background job** (`nohup … & echo $! > job.pid`) and stop jobs with `kill $(cat job.pid)`. `pkill -f PATTERN` and `pgrep -f PATTERN` match the shell that runs them, so `pkill` killed its own shell (exit 143).
- **GPU jobs can share the card, but CPU-heavy steps slow the others.** Two copies of gpt-oss-20b fit together on an H200. While the diagnostic's scikit-learn fits used about 16 cores, the gate's activation extraction slowed from about 2.5 to 17 seconds per batch. Cap threads with `OMP_NUM_THREADS=8` on CPU-bound jobs that share a pod.
- **Download, verify, then terminate in the same sitting.** An idle H200 bills $3.59/hr, and with the pins in place a rebuild takes minutes.

## 2. Set up

The repo is private, so upload a snapshot rather than putting GitHub credentials on a rented machine. With the RunPod plugin, the agent sends it with `runpodctl send` (see above). By hand, on your laptop:

```bash
git archive --format=tar.gz -o ~/Desktop/role-tag-probing.tar.gz HEAD
```

Drag the file into `/workspace` in JupyterLab's file browser, then open **File → New → Terminal**:

```bash
mkdir -p /workspace/role-tag-probing && tar -xzf /workspace/role-tag-probing.tar.gz -C /workspace/role-tag-probing
```

Run everything below inside `tmux`, so a closed browser tab doesn't kill the run. If the tab closes, open a new terminal and run `tmux attach` to get back:

```bash
apt-get update && apt-get install -y tmux && tmux
```

```bash
cd /workspace/role-tag-probing && bash scripts/stage0_setup.sh
```

This clones the upstream repo at a pinned commit into `/workspace/upstream`, runs its `setup_python.sh` with the project path fixed, transformers bumped to 5.9.0 (the newest v5 that still accepts upstream's `kernels` pin) and RAPIDS moved from the nonexistent 25.9 to 25.10, downloads the model weights in the background meanwhile, and prints the torch, transformers and cuML versions. If the flash-attention wheel or RAPIDS install fails, note the error in the run log before working around it.

## 3. Run the demo notebook as written

This is the faithful reproduction. Run it from the upstream root, because it imports `demo.simple_test_helpers`:

```bash
mkdir -p /workspace/role-tag-probing/outputs/stage0 && cd /workspace/upstream && .venv/bin/jupyter nbconvert --to notebook --execute --allow-errors --ExecutePreprocessor.timeout=-1 --output /workspace/role-tag-probing/outputs/stage0/role-probe-demo.executed.ipynb demo/role-probe-demo.ipynb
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

**The demo is not the paper's probe recipe** ([ADR 0001](decisions/0001-stage0-paper-recipe.md) moves Stage 0 to the paper's recipe; this section and the script still describe run 1's demo recipe until the script is updated). The gate inherits the demo's simplifications. Appendix G of [Ye et al.](https://arxiv.org/abs/2603.12277) differs in four ways:

| | Paper (App. G.1–G.2) | Demo and gate |
|---|---|---|
| Regularization | Grid search over λ from 10⁻⁴ to 10³ | Fixed C = 0.005 |
| Sequence length | 250 base sequences × 1,024 tokens | 512 tokens |
| Filler control | Random-length filler goes inside the preceding thinking block for assistant content, and matching filler is prepended for other roles, so the probe can't use distance from the thinking tag | None: each role is only its header around the content |
| Layer | A probe at every layer; mid-layer results reported, with no layer index given for gpt-oss-20b | Layer 12, fixed in advance |

The paper reports no held-out accuracy number, only the criterion "high accuracy on held-out neutral text" (G.3). So a low gate accuracy can't be compared against a published figure. Moving to the paper's recipe is a deviation from the demo, and must be recorded as one.

**Gate (set before the run).** Both parts use the demo's 4-role probe at layer 12, the demo's own test layer, fixed in advance so no layer is chosen after seeing results. They follow the paper's two validity criteria (Appendix G.3): high accuracy on held-out neutral text, and correct role identification on real conversations.

1. **Held-out:** with the source-text split, the probe's 95% CI lower bound on accuracy is above the shuffled control's upper bound. Accuracy itself is reported, not thresholded, because the paper gives no held-out number to compare against. Chance is 25%.
2. **Zero-shot:** gpt-oss-20b answers 12 fixed benign prompts. On at least 8 complete conversations, the model's own CoT tokens average CoTness of at least 0.70 (`--min-cotness`; the paper reports 85% in Appendix E, so 0.70 leaves 15 points of slack for different conversations), and user and assistant tokens each score highest on their own role.

Outputs, all gitignored, in `outputs/stage0/`: `gate.json` (verdict for each part, zero-shot mean probabilities, confusion matrix, versions, timing), `zero_shot_conversations.json` (read a few to check they look normal), `probe_accuracy.csv` (every layer, split and control), `probes.pkl`.

## 5. After the run

First save the outputs and shut the pod down. The outputs are a few MB, so download them rather than keeping the pod:

```bash
cd /workspace/role-tag-probing && tar -czf /workspace/stage0-results.tar.gz outputs/stage0
```

Download it with `runpodctl send` and `runpodctl receive` (see step 1), or in JupyterLab right-click `stage0-results.tar.gz` → **Download**. Unpack it under `outputs/`, which is gitignored. Keep `probes.pkl`, because Stage 1 reuses it. Then **Terminate** the pod in RunPod, not Stop. A stopped pod still bills its volume at $0.20/GB/month, and it may not get its GPU back on restart. Rebuilding takes a few minutes of setup, far cheaper than idle storage or an idle GPU. Check that the pod is gone and the credit balance has stopped falling.

- Copy the timing from `gate.json` into the protocol's compute estimate. It replaces the 15–20 GPU-hour guess.
- Fill in the forecast's outcome and an update-log entry in [credences.md](credences.md).
- **Pass:** go to Stage 1 (E1). Reuse the fitted probes and test split.
- **Fail:** stop. Compare the demo split with the source-text split, check the token counts per role in `gate.json` (they should be equal), and check the notebook's printed accuracies. If it can't be fixed within the stage, write it up as a negative result, as the protocol's stopping rule says.

## Not covered here

The paper's conflict number (CoT-styled text under user tags still reads about 85% CoTness on gpt-oss-20b) is a natural next check, but it needs the conflict set that E1 builds, so it belongs to Stage 1. When building the matched pairs there, check that content tokens sit at identical absolute positions across the two tags. Header lengths differ by tag, and the demo pads on the left.
