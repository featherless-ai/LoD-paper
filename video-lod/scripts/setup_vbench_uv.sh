#!/usr/bin/env bash
set -euo pipefail

# VBench currently pins tokenizers==0.13.3, which has wheels for Python 3.10
# but not Python 3.12. Keep this environment separate from ComfyUI.
VBENCH_ROOT="${VIDEO_LOD_VBENCH_ROOT:-$HOME/work/VBench}"
VBENCH_ENV="${VIDEO_LOD_VBENCH_ENV:-$HOME/.venvs/video-lod-vbench}"
VBENCH_COMMIT="${VIDEO_LOD_VBENCH_COMMIT:-fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490}"
PYTORCH_INDEX="${VIDEO_LOD_PYTORCH_INDEX:-https://download.pytorch.org/whl/cu130}"

if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
elif [[ -x "$HOME/.local/bin/uv" ]]; then
    UV_BIN="$HOME/.local/bin/uv"
else
    echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

"$UV_BIN" python install 3.10

if [[ ! -d "$VBENCH_ROOT/.git" ]]; then
    mkdir -p "$(dirname "$VBENCH_ROOT")"
    git clone https://github.com/Vchitect/VBench.git "$VBENCH_ROOT"
fi

git -C "$VBENCH_ROOT" fetch --quiet origin "$VBENCH_COMMIT"
git -C "$VBENCH_ROOT" checkout --quiet --detach "$VBENCH_COMMIT"

# The pinned VBench revision rejects newer CUDA version strings in setup.py,
# although the Python code and extensions used by this panel work with them.
VBENCH_SETUP="$VBENCH_ROOT/setup.py" "$UV_BIN" run --no-project --python 3.10 python - <<'PY'
import os
import re
from pathlib import Path

path = Path(os.environ["VBENCH_SETUP"])
text = path.read_text()
new = 'if cuda_version not in ["11.6", "11.7", "11.8", "12.1", "12.8", "13.0"]:'
patched, count = re.subn(r"if cuda_version not in \[[^\n]+\]:", new, text)
if count != 1:
    raise SystemExit(f"Unknown CUDA guard in {path}; inspect the pinned checkout")
path.write_text(patched)
PY

"$UV_BIN" venv --python 3.10 --clear "$VBENCH_ENV"
"$UV_BIN" pip install --python "$VBENCH_ENV/bin/python" torch torchvision --index "$PYTORCH_INDEX"
"$UV_BIN" pip install --python "$VBENCH_ENV/bin/python" --no-build-isolation -e "$VBENCH_ROOT"

"$VBENCH_ENV/bin/python" - <<'PY'
import torch
import vbench

print(f"VBench: {vbench.__file__}")
print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in the VBench environment")
print(f"GPU: {torch.cuda.get_device_name(0)}")
PY

cat <<EOF

VBench is ready.
  checkout: $VBENCH_ROOT
  python:   $VBENCH_ENV/bin/python

Weights are downloaded lazily into ~/.cache/vbench by the first evaluation.
EOF
