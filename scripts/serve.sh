#!/usr/bin/env bash
# Arayüzü başlatır: http://127.0.0.1:8765/  (yalnız bu bilgisayar)
# Kullanım: bash scripts/serve.sh runs/v2/<profil>/<ad>/seed42     (koşu verilmezse eski demo modeli)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate
if [ $# -ge 1 ]; then exec python -m ser.serve --run "$1"; else exec python ui/server.py; fi
