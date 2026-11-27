#!/bin/bash
# Stage 0 environment setup on a rented H100 (RunPod-style box, root, CUDA 12, /workspace volume).
#
# Clones the upstream repo at a pinned commit and runs its setup_python.sh with two fixes:
#   1. its hardcoded PROJECT_DIR points at this clone instead of the authors' path;
#   2. transformers is bumped from 4.57.5 to v5, because the demo notebook refuses to run below v5.
#
# Usage (on the GPU box):
#   bash scripts/stage0_setup.sh            # defaults below
#   UPSTREAM_DIR=/workspace/upstream bash scripts/stage0_setup.sh
set -euo pipefail

UPSTREAM_REPO="https://github.com/role-confusion/prompt-injection-as-role-confusion.git"
UPSTREAM_SHA="ec333c40fd43fe991e1ebf66765051b6d7e35784"  # master on 2026-11-27
UPSTREAM_DIR="${UPSTREAM_DIR:-/workspace/upstream}"
TRANSFORMERS_SPEC="${TRANSFORMERS_SPEC:-transformers>=5,<6}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ ! -d "$UPSTREAM_DIR/.git" ]; then
  git clone "$UPSTREAM_REPO" "$UPSTREAM_DIR"
fi
git -C "$UPSTREAM_DIR" fetch --quiet origin
git -C "$UPSTREAM_DIR" checkout --quiet "$UPSTREAM_SHA"

# Patch a copy so the upstream checkout stays clean.
PATCHED="$UPSTREAM_DIR/setup_python.stage0.sh"
sed \
  -e "s|^PROJECT_DIR=.*|PROJECT_DIR=\"$UPSTREAM_DIR\"|" \
  -e "s|transformers==4.57.5|\"$TRANSFORMERS_SPEC\"|" \
  "$UPSTREAM_DIR/setup_python.sh" > "$PATCHED"

grep -q "PROJECT_DIR=\"$UPSTREAM_DIR\"" "$PATCHED" || { echo "PROJECT_DIR patch failed"; exit 1; }
grep -q "transformers>=5" "$PATCHED" || { echo "transformers patch failed"; exit 1; }

bash "$PATCHED"

PY="$UPSTREAM_DIR/.venv/bin/python"
"$PY" - <<'EOF'
import torch, transformers, cuml
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__)
print("cuml", cuml.__version__)
assert transformers.__version__.split(".")[0] == "5", "demo needs transformers v5"
EOF

echo "Setup done. Python: $PY"
