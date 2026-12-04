#!/bin/bash
# Stage 0 environment setup on a rented H100 (RunPod-style box, root, CUDA 12).
#
# Everything (the upstream clone, its venv, the uv/pip/HF caches and the weights) goes on the
# container disk under /root, never on /workspace. On some RunPod Secure Cloud hosts /workspace is a
# MooseFS FUSE network mount: there `uv venv` hung on its cache lock and wheel installs crawled at
# about 15 MB/s, against about 117 MB/s once everything moved to /root (run 3, 2026-12-03). The image
# points UV_CACHE_DIR, PIP_CACHE_DIR, HF_HOME and VIRTUALENV_OVERRIDE_APP_DATA at /workspace, and
# upstream's setup_python.sh sets UV_CACHE_DIR and UV_PYTHON_INSTALL_DIR there, so both are overridden below.
#
# Clones the upstream repo at a pinned commit and runs its setup_python.sh with these fixes:
#   1. its hardcoded PROJECT_DIR points at this clone instead of the authors' path;
#   2. transformers is bumped from 4.57.5 to 5.9.0, because the demo notebook refuses to run below
#      v5. 5.9.0 was the newest release when upstream published (2026-05-31), and it still accepts
#      upstream's kernels==0.11.5 at runtime; from about 5.16, transformers rejects kernels outside a
#      narrow range (5.24 wants 0.18.x), which would break the flash-attention-3 load;
#   3. RAPIDS cudf/cuml move from 25.9.* to 25.10.*: RAPIDS has no 25.9 release, so the
#      upstream pin can't install (checked against pypi.org and pypi.nvidia.com on 2026-12-01;
#      the patched set resolves for linux x86_64 / Python 3.12);
#   4. scikit-learn is pinned to 1.7.2 after the upstream installs, because cuML 25.10 fails to
#      import with scikit-learn >= 1.8 (found on the first H200 run, 2026-12-02).
# It also downloads the gpt-oss-20b weights in the background while packages install, into the
# cache both the notebook and the gate script read (/root/hf), so no GPU time waits on them.
#
# Usage (on the GPU box):
#   bash scripts/stage0_setup.sh            # defaults below
#   UPSTREAM_DIR=/root/upstream bash scripts/stage0_setup.sh
set -euo pipefail

UPSTREAM_REPO="https://github.com/role-confusion/prompt-injection-as-role-confusion.git"
UPSTREAM_SHA="ec333c40fd43fe991e1ebf66765051b6d7e35784"  # master on 2026-11-27
UPSTREAM_DIR="${UPSTREAM_DIR:-/root/upstream}"
TRANSFORMERS_SPEC="${TRANSFORMERS_SPEC:-transformers==5.9.0}"
RAPIDS_SPEC="${RAPIDS_SPEC:-25.10.*}"
HF_CACHE="${HF_CACHE:-/root/hf}"
LOG_DIR="${LOG_DIR:-/root}"

# Keep every cache off /workspace (see the header).
export UV_CACHE_DIR=/root/.uv-cache PIP_CACHE_DIR=/root/.cache/pip HF_HOME=/root/.cache/huggingface \
  VIRTUALENV_OVERRIDE_APP_DATA=/root/.cache/virtualenv
mount | grep -q " /workspace type fuse" && echo "Note: /workspace is a FUSE network mount; keep outputs small there."

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Prefetch the model weights (~14GB) in parallel with the installs below.
mkdir -p "$HF_CACHE"
(
  python3 -m pip install -q --break-system-packages huggingface_hub 2>/dev/null \
    || python3 -m pip install -q huggingface_hub
  python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('openai/gpt-oss-20b', cache_dir='$HF_CACHE', ignore_patterns=['original/*', 'metal/*'])
print('prefetch done')
"
) > "$LOG_DIR/prefetch.log" 2>&1 &
PREFETCH_PID=$!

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
  -e "s|cudf-cu12==25\.9\.\*|cudf-cu12==$RAPIDS_SPEC|" \
  -e "s|cuml-cu12==25\.9\.\*|cuml-cu12==$RAPIDS_SPEC|" \
  -e "s|^export UV_CACHE_DIR=.*|export UV_CACHE_DIR=$UV_CACHE_DIR|" \
  -e "s|^export UV_PYTHON_INSTALL_DIR=.*|export UV_PYTHON_INSTALL_DIR=/root/.uv-python|" \
  "$UPSTREAM_DIR/setup_python.sh" > "$PATCHED"

grep -q "PROJECT_DIR=\"$UPSTREAM_DIR\"" "$PATCHED" || { echo "PROJECT_DIR patch failed"; exit 1; }
grep -q "$TRANSFORMERS_SPEC" "$PATCHED" || { echo "transformers patch failed"; exit 1; }
grep -q "cuml-cu12==$RAPIDS_SPEC" "$PATCHED" || { echo "RAPIDS patch failed"; exit 1; }
if grep -q "/workspace" "$PATCHED"; then echo "upstream setup still points at /workspace:"; grep -n "/workspace" "$PATCHED"; exit 1; fi

bash "$PATCHED"

# cuML 25.10 imports a scikit-learn private API removed in 1.8 (BaseEstimator._get_default_requests),
# and the unpinned install pulls the newest scikit-learn (1.9.1 on 2026-12-02), so pin it below 1.8.
PATH="$HOME/.local/bin:$PATH" uv pip install --python "$UPSTREAM_DIR/.venv/bin/python" "scikit-learn==1.7.2"
# The demo streams allenai/dolma3_mix, whose shards are .zst; fsspec needs zstandard to read them.
PATH="$HOME/.local/bin:$PATH" uv pip install --python "$UPSTREAM_DIR/.venv/bin/python" zstandard

PY="$UPSTREAM_DIR/.venv/bin/python"
"$PY" - <<'EOF'
import torch, transformers, cuml
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__)
print("cuml", cuml.__version__)
assert transformers.__version__.split(".")[0] == "5", "demo needs transformers v5"
EOF

if wait "$PREFETCH_PID"; then
  echo "Weights cached in $HF_CACHE"
else
  echo "Weight prefetch failed (see $LOG_DIR/prefetch.log); the first model load will download them instead"
fi

echo "Setup done. Python: $PY"
