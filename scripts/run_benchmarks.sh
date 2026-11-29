#!/usr/bin/env bash
# Benchmark A (eski protokol) + deney matrisi. open_baseline manifestini ve özellik deposunu kullanır.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate
E=configs/v2/experiments
for k in 0 1 2 3 4 5; do python -m ser.train --config $E/legacy_ravdess8.yaml --set split.fold=$k; done
for v in 0 1 2 3 4 5; do python -m ser.train --config $E/cross_ravdess_to_emodb.yaml --set split.val_fold=$v; done
for v in 0 1 2 3 4; do python -m ser.train --config $E/cross_emodb_to_ravdess.yaml --set split.val_fold=$v; done
for c in e3_no_augment e5_layers_6_12 e6_count_sampling e7_partial_top4; do python -m ser.train --config $E/$c.yaml; done
# k-katlı/çapraz koşularda test, katın kendisidir (eski protokol); her koşu için:
for r in runs/v2/open_baseline/legacy_ravdess8/*/seed* runs/v2/open_baseline/cross_*/*/seed*; do
  [ -f "$r/eval/test/metrics.json" ] || python -m ser.evaluate --run "$r" --split test --bootstrap 500
done
python -m ser.report --runs runs/v2 --out reports/v2/summary.md
