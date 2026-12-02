#!/usr/bin/env bash
# Build the Python environment (.venv) with uv. Usage: bash setup.sh
# Needs: uv (https://docs.astral.sh/uv/), Linux + NVIDIA GPU for normal speed (CPU works, slowly).
# Behind a proxy: export http_proxy / https_proxy first.
set -euo pipefail
cd "$(dirname "$0")"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
uv python install 3.13
uv sync --python 3.13
# Optional CUDA kernels for the Qwen3.5 (Gated DeltaNet) backbone: faster on GPU; without them transformers falls back to
# its PyTorch implementation (same results, slower). Skip with NO_KERNELS=1.
if [ "${NO_KERNELS:-0}" != 1 ]; then
  uv pip install "flash-linear-attention==0.5.2" "triton>=3.7.1,<3.8"
  uv pip install --no-deps "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
fi
echo "done: run with  .venv/bin/python scripts/pricing_predict.py --run models/pricing-g4-nopref --queries examples/queries.jsonl"
