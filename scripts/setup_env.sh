#!/usr/bin/env bash
# Yeni .venv kurulumu (Linux/macOS). Sistem Python'una global kurulum yapmaz.
# Kullanım: bash scripts/setup_env.sh [python3.12]   (CUDA için önce TORCH_INDEX_URL ayarlayın)
#   örn. TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${1:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3.13 python3; do command -v "$c" >/dev/null && PY="$c" && break; done
fi
echo "Python: $($PY --version)"
[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
if [ -n "${TORCH_INDEX_URL:-}" ]; then
  python -m pip install torch torchaudio --index-url "$TORCH_INDEX_URL"
fi
python -m pip install -r requirements-v2.txt
python -m pip check
python -m ser.doctor --config configs/v2/natural_en_de.yaml --freeze
