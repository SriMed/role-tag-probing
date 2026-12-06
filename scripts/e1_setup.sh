#!/bin/bash
# E1 environment on the GPU pod: Stage 0's environment (scripts/stage0_setup.sh) plus concept-erasure.
#
# concept-erasure 0.2.4 depends only on torch, so it can't move the numpy or scikit-learn versions
# cuML 25.10 needs (resolved for x86_64 / Python 3.12 against torch 2.9.1, transformers 5.9.0 and
# scikit-learn 1.7.2 on 2026-12-05).
#
# Usage, from the repo root on the pod:  bash scripts/e1_setup.sh
set -euo pipefail
UPSTREAM_DIR="${UPSTREAM_DIR:-/root/upstream}"
bash "$(dirname "$0")/stage0_setup.sh"
# Keep uv's cache on the container disk: the pod's env points UV_CACHE_DIR at /workspace, which is a slow
# network mount on some hosts (cost about 6 minutes on E1 rental 1).
UV_CACHE_DIR=/root/.uv-cache PATH="$HOME/.local/bin:$PATH" uv pip install --python "$UPSTREAM_DIR/.venv/bin/python" "concept-erasure==0.2.4"
"$UPSTREAM_DIR/.venv/bin/python" - <<'PY'
import concept_erasure, cuml, datasets, sklearn, torch, transformers, yaml
assert transformers.__version__ == "5.9.0", transformers.__version__
assert sklearn.__version__ == "1.7.2", sklearn.__version__
print("e1 imports ok: torch", torch.__version__, "transformers", transformers.__version__, "cuml", cuml.__version__)
PY
echo "E1 setup done"
