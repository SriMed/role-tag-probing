# Stage 0 runbook: reproduce the perceived-role probes

This runbook retrains the perceived-role probes of [Ye, Cui and Hadfield-Menell](https://arxiv.org/abs/2603.12277) on gpt-oss-20b and checks them on held-out neutral text and on the model's own conversations. It has two parts, and the second needs the first's outputs:

- **[The gate](#3-run-the-gate) (run 2's recipe)** uses the paper's Appendix G with a filler control. It generates the conversations and fits the filler probes. In this project it passed the held-out check and **failed** the zero-shot check, because the authors don't use filler for gpt-oss.
- **[The no-filler rescoring](#4-fit-the-no-filler-probes-e1-uses) (run 3's recipe)** fits the probes that cleared Stage 0 and that E1 uses.

Expect the first gate to report a failure. [ADR 0001](decisions/0001-stage0-paper-recipe.md) and [ADR 0002](decisions/0002-stage0-partial-result.md) explain why the recipe changed, and the [results page](results.md#stage-0-reproducing-the-perceived-role-probes) has the numbers to compare against. Nothing here needs an API key.

## 1. Rent a GPU

**Card.** An NVIDIA Hopper card (H100 or H200) with at least 80GB of memory. The code loads a flash-attention 3 kernel that targets Hopper and fits probes with RAPIDS cuML, which needs an NVIDIA GPU. The A100, RTX PRO 6000 and AMD cards are untested.

**System RAM.** At least 128GB. The gate keeps four layers of activations in memory, about 34GB, and briefly twice that while filtering.

**Disk.** 60GB of container disk. It holds 13.8GB of model weights, 15–20GB of Python environment and caches, the repo and the outputs.

**Time and cost.** In this project, each run took 25–45 minutes of rental and cost $1.50–$2.60 at $3.19–$3.59 an hour (December 2026).

The setup script assumes a root shell with CUDA 12, as on [RunPod](https://www.runpod.io/pricing)'s PyTorch template. Two problems seen there:

- **Slow `/workspace`.** On some hosts it is a network filesystem, where `uv venv` hung and installs crawled. The setup script keeps everything on the container disk under `/root`.
- **A card that looks healthy but isn't.** `nvidia-smi` can show an idle card while every CUDA call fails. Test it before setup, and change hosts if this fails:

```bash
python -c "import torch; print(torch.zeros(1, device='cuda'))"
```

## 2. Set up

Before renting, run the gate's tests from the repo root. They need no GPU, and [`uv`](https://docs.astral.sh/uv/) installs what they use:

```bash
uv run --no-project --python 3.12 --with numpy==2.2.6 --with pandas --with pyarrow --with pyyaml --with scipy --with scikit-learn --with torch==2.9.1 --with pytest python -m pytest tests/test_stage0_gate.py
```

[`scripts/stage0_dryrun.py`](../scripts/stage0_dryrun.py) also checks the corpora, prompts and token labels on a CPU; its header has the setup.

On the GPU machine, work inside `tmux` so that a dropped connection doesn't stop the run. Clone the repo:

```bash
git clone https://github.com/SriMed/role-tag-probing /root/role-tag-probing
```

```bash
cd /root/role-tag-probing && bash scripts/stage0_setup.sh
```

This clones the authors' repo at a pinned commit into `/root/upstream`, builds its Python environment with three version fixes (transformers 5.9.0, RAPIDS 25.10 and scikit-learn 1.7.2), and downloads the model weights. It prints the torch, transformers and cuML versions when it finishes.

## 3. Run the gate

This is run 2's recipe, with the filler control.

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

## 4. Fit the no-filler probes E1 uses

This step takes the gate's completed conversations and its train, dev and test split, fits probes with and without filler, and scores both on the same conversations:

```bash
cd /root/role-tag-probing && /root/upstream/.venv/bin/python scripts/stage0_diagnose_zs.py --upstream /root/upstream --run2 outputs/stage0 --out outputs/stage0-diag
```

It took about 15 minutes on an H100 NVL. `outputs/stage0-diag/` then holds:

- `diagnose_zs.json`: CoTness by layer, recipe and averaging method.
- `zero_shot_probs_all.csv.gz`: every token's role probabilities.
- `probes_e1_layer.pkl`: the layer-16 probes, with held-out accuracy and the shuffled-label control. E1 uses the no-filler one.

This project's run gave 0.874 held-out accuracy (95% CI 0.843–0.901) and 0.693 CoTness (0.598–0.785), averaged per conversation. Regenerated conversations will differ, so the CoTness figure won't match exactly.

## 5. Save the outputs and stop the rental

The gate's and the rescoring's outputs are small. Archive them, download the archive, then terminate the machine rather than stopping it, since a stopped machine can still bill for storage:

```bash
cd /root/role-tag-probing && tar -czf /root/stage0-results.tar.gz outputs/stage0 outputs/stage0-diag
```

## If something fails

| Symptom | What to check |
| --- | --- |
| A dependency breaks on import | The version pins in `scripts/stage0_setup.sh` |
| Both processes try to download the attention kernel at once | Start the zero-shot process first, and the main run once it logs `model loaded` |
| GPU out of memory during extraction | Batch 8 peaks at about 25GB, next to two 13GB copies of the model |
| The main run waits for zero-shot outputs | It stops if `zero_shot.failed` appears, and times out after 60 minutes |
| Token counts per role differ in `gate.json` | They should be equal; a difference means the labelling is wrong |
| The chosen layer or λ sits at the edge of its grid | `dev_selection.csv`; widen the grid |
| Few conversations complete | `zero_shot_raw.json` shows every generation and where it stopped |
