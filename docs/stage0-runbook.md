# Stage 0 runbook: reproduce the perceived-role probes

Goal, from the [protocol](protocol.md#30-hour-plan): retrain the perceived-role probes on gpt-oss-20b with the paper's recipe (Appendix G; [ADR 0001](decisions/0001-stage0-paper-recipe.md)) and confirm they separate tags on held-out neutral text. The commands below reproduce the original run-level gate. Run 3 cleared Stage 0 with the paper-aligned diagnostic in [ADR 0002](decisions/0002-stage0-partial-result.md). Nothing in this stage needs OpenRouter.

## Before you start

- Fill in the Stage 0 forecast in [credences.md](credences.md) before anything runs. The agent's prediction goes in the Stage 0 issue *after* yours, so neither of you sees the other's first. Each prediction states the expected result, the reasoning, and the result that would change course.
- The gate rule below is frozen once the run starts.
- Run the fixture tests for the gate's split, control and bootstrap logic (no GPU needed): `python -m pytest tests`.

**Pre-rental review (standard before every GPU rental).** Do this with the agent before renting, and post the result in the stage's issue:

1. **Every paper-derived value is checked:** each number or method the run takes from the paper has a row in `references/notes.md` (local, gitignored) marked "matches" or "deviates" with an ADR or issue link. Any "unchecked" row blocks the rental. Runs 1 and 2 each lost a rental to a value that was checkable on CPU: the demo's simplifications, then a single-example bar and a filler control the authors don't use for gpt-oss.
2. **Tests pass:** `python -m pytest tests`.
3. **CPU dry run of everything that doesn't need the GPU:** `scripts/stage0_dryrun.py` (setup in its header). It streams the real corpora, builds every prompt with the real tokenizer, checks the labeller on a sample, and prints the token counts that set RAM, GPU memory and run time. Run 1's two on-pod failures (a scikit-learn incompatibility and the missing `zstandard`) were exactly this kind of failure.
4. **Walk each GPU step and ask what fails, what it costs, and how the run limits the damage.** The table below is the Stage 0 answer.
5. **Parallelize:** anything that doesn't need another step's result runs at the same time.
6. **Size the pod from the dry run's numbers:** pick the card, RAM and disk, state the hourly price and expected total, then record the forecasts.
7. **Agent context has room for the whole run:** if the session is close to compaction, the agent posts a handoff to the issue and the user runs `/compact` (the agent can't) or resumes fresh, before the pod is created. Compaction mid-run stalls work while the pod bills.

| Step | Failure | Containment |
|---|---|---|
| Setup | A dependency breaks on import | Pins in `stage0_setup.sh`; the setup script imports torch, transformers and cuML before finishing |
| Model load, two processes | Both download the FA3 kernel at once and collide | Start the zero-shot process first; start the main run once it logs `model loaded` |
| Extraction | GPU out of memory: upstream upcasts full-vocabulary logits to fp32 each batch | Batch 8 is about 8GB of logits, ~25GB peak, next to two 13GB model copies on an 80GB card |
| Extraction | CPU out of memory | The dry run measured 34GB of activations, ~67GB peak; a 128GB pod leaves headroom |
| Zero-shot | A kernel rejects padded batched generation | Falls back to one prompt at a time and logs it |
| Zero-shot | Generations run long | 4,096-token cap; every raw generation saved to `zero_shot_raw.json` |
| Zero-shot process crashes | The main run waits forever | It writes `zero_shot.failed`, and the main run stops on it; the wait also times out after 60 minutes |
| Any hang | Pod bills while idle | Every process runs under `timeout`; poll the logs and terminate as soon as outputs are downloaded |

**While running:** log in the Stage 0 issue anywhere setup stalled or a result looked fragile, since these are candidates for the next check. If one blocker resists about 30 minutes of debugging, stop and report what was tried and the options, rather than keep debugging alone.

## 1. Rent the box

A Hopper-class NVIDIA card (H100 or H200). The demo loads a flash-attention 3 kernel, which targets Hopper, and fits probes with RAPIDS cuML, which needs an NVIDIA GPU. So don't substitute an A100 (older generation), an RTX PRO 6000 (newer Blackwell generation) or AMD cards (MI300X and similar), even when they're cheaper or available. Also allow at least 128GB of system RAM. The gate script keeps four layers of activations for 250 texts × 5 tags × up to about 1,300 tokens in memory, about 30GB, and briefly twice that while filtering.

**On RunPod.** These steps use [RunPod](https://www.runpod.io/pricing): it bills by the second, its template gives a container disk, a `/workspace` volume, JupyterLab and a browser terminal. `stage0_setup.sh` puts everything on the container disk under `/root`; `/workspace` is used only to move files in and out. Vast.ai is cheaper but is a marketplace of individual hosts, so you have to vet each machine yourself.

1. Add about $25 of credit. Stage 0 needs well under one GPU hour. Run 1 on 2026-12-02 took 44 minutes of pod time in total, about $2.60 on an H200: setup took about 2 minutes once the pins in `stage0_setup.sh` were in place, and one gate pass took 13 minutes. The rest was debugging and a diagnostic. Run 2 (paper recipe, same day) took about 25 minutes of pod time, about $1.50: 5 minutes of setup, a 16-minute gate pass, and the download. Run 3 (the zero-shot diagnostic, 2026-12-03) took about 35 minutes on an H100 NVL at $3.19/hr, about $1.86. That included roughly 10–15 minutes lost to the `/workspace` problem described under step 4, and a 15-minute script run.
2. **Pods → Deploy**, then choose the **PyTorch** template (2.8.0 with CUDA 12.8 when written). The setup script builds its own environment, so the template's torch version doesn't matter.
3. Pick the GPU. Search `H100`, open the **Available** tab, and allow Community Cloud in **Filter**. Take the first available card, in this order:

   | Card | Community | Secure | Note |
   | --- | --- | --- | --- |
   | H100 PCIe | $1.99/hr | $2.89/hr | First choice |
   | H100 NVL | $2.59/hr | $3.19/hr | 94GB VRAM, same chip family |
   | H100 SXM | $2.69/hr | $4.39/hr | |
   | H200 SXM | $3.59/hr | $5.29/hr | Last resort; the paper's card. Run 1 used Community at $3.59/hr on 2026-12-02 |

   Prices are from RunPod's pricing page and deploy screen, checked 2026-12-01. Check the pod lists at least 128GB of RAM. If no Hopper card is free, wait and check back; capacity moves within hours.
4. Expand **Storage**:
   - **Container disk:** 60GB. It holds everything: 13.8GB of gpt-oss-20b weights, about 15–20GB of Python environment and caches, the repo and the outputs.
   - **Volume disk:** 10GB at `/workspace`, used only to move files in and out. Pods are terminated in the same sitting, so nothing needs to persist.
   - Leave **Network volume** off. It ties the pod to one data center, which makes a free H100 harder to find.
   - **Why not `/workspace`:** on some Secure Cloud hosts it's a network FUSE filesystem (MooseFS, `mfs#…` in `mount`) even with no network volume. The image and upstream's `setup_python.sh` point the uv, pip and Hugging Face caches there. On MooseFS, `uv venv` hung on a lock and wheel installs crawled at about 15 MB/s. On the container disk the same host downloaded at about 117 MB/s, and setup took about 2 minutes (run 3, H100 NVL, US-KS-2, 2026-12-03). `stage0_setup.sh` now overrides those paths and stops if upstream's script still points at `/workspace`.
5. Deploy. When the pod shows **Running**, **Connect → JupyterLab**.
6. **Check the GPU before setup**, with the image's own torch: `python -c "import torch; print(torch.zeros(1, device='cuda'))"`. `nvidia-smi` alone isn't enough. On E1's first rental (2026-12-06, H200 Community), `nvidia-smi` showed an idle card, but every CUDA call failed with `cudaErrorDevicesUnavailable` and `nvidia-smi -q` reported `GPU Recovery Action: Reset`. That surfaced only after the 5-minute setup, when the model load failed. If the check fails, terminate the pod and rent another host; it can't be fixed from inside the container.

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

Drag the file into `/workspace` in JupyterLab's file browser, then open **File → New → Terminal** and unpack it onto the container disk:

```bash
mkdir -p /root/role-tag-probing && tar -xzf /workspace/role-tag-probing.tar.gz --no-same-owner -C /root/role-tag-probing
```

Run everything below inside `tmux`, so a closed browser tab doesn't kill the run. If the tab closes, open a new terminal and run `tmux attach` to get back:

```bash
apt-get update && apt-get install -y tmux && tmux
```

```bash
cd /root/role-tag-probing && bash scripts/stage0_setup.sh
```

This clones the upstream repo at a pinned commit into `/root/upstream`, keeps every cache under `/root`, runs its `setup_python.sh` with the project path fixed, transformers bumped to 5.9.0 (the newest v5 that still accepts upstream's `kernels` pin) and RAPIDS moved from the nonexistent 25.9 to 25.10, downloads the model weights in the background meanwhile, and prints the torch, transformers and cuML versions. If the flash-attention wheel or RAPIDS install fails, note the error in the run log before working around it.

## 3. Run the gate

Run 1 (2026-12-02) also executed the upstream demo notebook as written. The paper-recipe gate doesn't need it, so skip it and save the GPU time.

Start the zero-shot generation first and the main run once it has loaded the model, so both don't download the attention kernel at once. The 12 conversations then generate while activations are extracted. The main run streams the corpus texts while its model loads, frees its copy of the model after extraction, runs the dev grid, and only then waits for the zero-shot outputs:

```bash
cd /root/role-tag-probing && PY=/root/upstream/.venv/bin/python && mkdir -p outputs/stage0
nohup timeout 90m $PY scripts/stage0_gate.py --upstream /root/upstream --out outputs/stage0 --generate-zero-shot-only > /root/zs.log 2>&1 & echo $! > /root/zs.pid
until grep -q "model loaded" /root/zs.log || grep -q Traceback /root/zs.log; do sleep 5; done
nohup timeout 120m $PY scripts/stage0_gate.py --upstream /root/upstream --out outputs/stage0 --zero-shot-dir outputs/stage0 > /root/gate.log 2>&1 & echo $! > /root/gate.pid
```

Follow progress with `grep -a '^\[stage0' /root/zs.log /root/gate.log`. Each process prints short stage markers with elapsed minutes. Dropping both `--generate-zero-shot-only` and `--zero-shot-dir` runs everything in one process, one step after the other. Expect about 20–25 minutes from the first launch: about 6 for extraction, 5–10 for the dev grid, and zero-shot finishing in between.

[`scripts/stage0_gate.py`](../scripts/stage0_gate.py) follows Appendix G of [Ye et al.](https://arxiv.org/abs/2603.12277), reusing the demo's model load, Harmony wrapping, activation site and labeller:

- **Data:** 250 C4 and Dolma3 texts of exactly 1,024 tokens, taken from long documents and truncated (125 from each source), each wrapped in all five tags. For assistant content, filler sits in a closed thinking block before the content. Every other role gets the same filler prepended before its tag. The filler is 32–256 tokens of corpus text, drawn from texts never used as content. Only each prompt's own-role content tokens are kept, so filler and tag tokens are never trained on.
- **Selection on dev:** texts are split by source into train, dev and test (60/20/20). The 4-role probe picks the layer from {8, 12, 16, 20} and λ from 10⁻⁴ to 10³ (cuML's C is 1/λ) by dev accuracy. Both are then frozen, and the probe is refit on train plus dev and scored once on test.
- **Shuffled-label control:** each sequence gets a random role label, and an identical probe is fit at the frozen layer and λ.
- **Bootstrap intervals** over held-out source texts.
- **5-role probe** at the frozen choice, because the replication set uses tool tags.
- **Zero-shot:** the 12 prompts are generated as one batch with a 4,096-token cap. Every raw generation, complete or not, is saved.

How this differs from the demo, and why, is in [ADR 0001](decisions/0001-stage0-paper-recipe.md). Run 1's demo-recipe gate is at commit fc6da8d.

**Gate (set before the run).** These are the paper's two validity criteria (G.3), applied to the 4-role probe at the frozen layer and λ:

1. **Held-out:** with the source-text split, the probe's 95% CI lower bound on accuracy is above the shuffled control's upper bound. Accuracy itself is reported, not thresholded, because the paper gives no held-out number to compare against. Chance is 25%.
2. **Zero-shot:** on at least 8 of the 12 conversations completing, the model's own CoT tokens average CoTness of at least 0.70 (`--min-cotness`; the original bar used the paper's single 85% example. Its comparable large-sample benchmark is 68% with per-conversation averaging), and user and assistant tokens each score highest on their own role.

Outputs, all gitignored, in `outputs/stage0/`:

- `gate.json`: the verdict for each part, the frozen layer and λ, the 5-role result, the confusion matrix, tokens per role, timing and versions.
- `dev_selection.csv`: dev accuracy for every layer and λ.
- `zero_shot_raw.json`: every generation, with its token count and whether it completed.
- `zero_shot_conversations.json`: the complete conversations.
- `zero_shot.pt`: zero-shot activations at the candidate layers.
- `probes.pkl`: the frozen 4-role and 5-role probes and the folds.

## 4. After the run

First save the outputs and shut the pod down. The outputs are a few MB, so download them rather than keeping the pod:

```bash
cd /root/role-tag-probing && tar -czf /workspace/stage0-results.tar.gz outputs/stage0
```

Download it with `runpodctl send` and `runpodctl receive` (see step 1), or in JupyterLab right-click `stage0-results.tar.gz` → **Download**. Unpack it under `outputs/`, which is gitignored. Keep `probes.pkl` with the run outputs. Stage 1 uses the saved no-filler layer-16 probe described in [ADR 0002](decisions/0002-stage0-partial-result.md). Then **Terminate** the pod in RunPod, not Stop. A stopped pod still bills its volume at $0.20/GB/month, and it may not get its GPU back on restart. Rebuilding takes a few minutes of setup, far cheaper than idle storage or an idle GPU. Check that the pod is gone and the credit balance has stopped falling.

- Copy the timing from `gate.json` into the protocol's compute estimate. It replaces the 15–20 GPU-hour guess.
- Fill in the forecast's outcome and an update-log entry in [credences.md](credences.md).
- **Pass:** go to Stage 1 (E1). Reuse the fitted probes and test split.
- **Fail:** stop. Check the token counts per role in `gate.json`, which should be equal. Check the dev table for a layer or λ at the edge of the grid. For zero-shot, read `zero_shot_raw.json` to see why generations didn't complete. If it can't be fixed within the stage, write it up as a negative result, as the protocol's stopping rule says.

## Not covered here

The paper's conflict number (CoT-styled text under user tags still reads about 85% CoTness on gpt-oss-20b) is a natural next check, but it needs the conflict set that E1 builds, so it belongs to Stage 1. When building the matched pairs there, check that content tokens sit at identical absolute positions across the two tags. Header lengths differ by tag, and the demo pads on the left.
