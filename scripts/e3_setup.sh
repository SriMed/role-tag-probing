#!/bin/bash
# E3 environment on the GPU pod (ADR 0005). Image: runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404, the image of
# the earlier rentals.
#
# Unlike E1's setup this skips the upstream clone, cuML and Jupyter: E3 needs only torch, transformers, kernels and
# the data stack. It syncs env/e3.lock.txt, which was resolved for x86_64 / Python 3.12 / CUDA 12.8 and matches the
# Stage 2 pod's final environment package for package (torch 2.9.1+cu128, transformers 5.9.0, kernels 0.11.5,
# huggingface-hub 1.33.0, numpy 2.2.6), plus pytest.
#
# Everything (venv, uv cache, weights) goes on the container disk under /root, never on /workspace, which is a slow
# FUSE network mount on some hosts (stage0_setup.sh). The gpt-oss-20b weights download in the background meanwhile.
#
# Usage, from the repo root on the pod:  bash scripts/e3_setup.sh
set -euo pipefail
VENV="${VENV:-/root/e3venv}"
HF_CACHE="${HF_CACHE:-/root/hf}"
export UV_CACHE_DIR=/root/.uv-cache PIP_CACHE_DIR=/root/.cache/pip HF_HOME=/root/.cache/huggingface \
  VIRTUALENV_OVERRIDE_APP_DATA=/root/.cache/virtualenv HF_HUB_ENABLE_HF_TRANSFER=1
for v in UV_CACHE_DIR PIP_CACHE_DIR HF_HOME; do
  case "${!v}" in /workspace*) echo "$v points at /workspace"; exit 1;; esac
done
mount | grep -q " /workspace type fuse" && echo "Note: /workspace is a FUSE network mount; keep outputs small there."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

mkdir -p "$HF_CACHE"
(
  uv run --no-project --with huggingface_hub==1.33.0 --with hf_transfer==0.1.9 python -c "
from huggingface_hub import snapshot_download
snapshot_download('openai/gpt-oss-20b', cache_dir='$HF_CACHE', ignore_patterns=['original/*', 'metal/*'])
print('prefetch done')
"
) > /root/prefetch.log 2>&1 &
PREFETCH_PID=$!

[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12
uv pip sync --python "$VENV/bin/python" --torch-backend cu128 env/e3.lock.txt

"$VENV/bin/python" - <<'PY'
import kernels, numpy, pandas, torch, transformers, yaml
assert transformers.__version__ == "5.9.0", transformers.__version__
assert torch.__version__.startswith("2.9.1"), torch.__version__
assert torch.cuda.is_available(), "no CUDA"
print("e3 imports ok: torch", torch.__version__, "transformers", transformers.__version__, "kernels", kernels.__version__,
      "numpy", numpy.__version__, "gpu", torch.cuda.get_device_name(0))
PY

if wait "$PREFETCH_PID"; then echo "Weights cached in $HF_CACHE"; else echo "Prefetch failed: see /root/prefetch.log"; exit 1; fi
echo "E3 setup done. PY=$VENV/bin/python"
