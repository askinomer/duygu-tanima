#!/usr/bin/env bash
# Hedef eğitim bilgisayarında tam v2 hattı. Her adım kaldığı yerden sürer; tekrar çalıştırmak güvenli.
# Kullanım: bash scripts/train_all.sh            (open_baseline + erişim varsa natural_en_de)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate
C=configs/v2

python -m ser.doctor --config $C/natural_en_de.yaml --gpu-test
[ -f pretrained/wavlm-large-hf/conversion.json ] || python src/convert_wavlm.py --download

# 0) duman testi (ayrı profil, ayrı klasör; nihai sonuç değildir)
python -m ser.data download --config $C/smoke.yaml
[ -f data/manifests/v2/smoke/manifest.csv ] || python -m ser.data prepare --config $C/smoke.yaml
python -m ser.data audit --config $C/smoke.yaml
python -m ser.train --config $C/smoke.yaml
python -m ser.train --config $C/smoke_full.yaml

# 1) open_baseline: tam açık veri (CREMA-D + RAVDESS + EmoDB 2.0)
python -m ser.data download --config $C/open_baseline.yaml
[ -f data/manifests/v2/open_baseline/manifest.csv ] || python -m ser.data prepare --config $C/open_baseline.yaml
python -m ser.data audit --config $C/open_baseline.yaml
python -m ser.features --config $C/open_baseline.yaml
python -m ser.train --config $C/open_baseline.yaml
python -m ser.train --config $C/open_baseline_partial.yaml
python -m ser.train --config $C/open_baseline_full.yaml

# 1b) eski benchmark (A) ve deney matrisi
bash scripts/run_benchmarks.sh

# 2) natural_en_de: MSP-Podcast erişimi varsa (yoksa prepare profili EKSİK raporlar ve burada durur)
python -m ser.data status --config $C/natural_en_de.yaml
if [ -d data_external/msp_podcast/Labels ]; then
  [ -f data/manifests/v2/natural_en_de/manifest.csv ] || python -m ser.data prepare --config $C/natural_en_de.yaml
  python -m ser.data audit --config $C/natural_en_de.yaml
  python -m ser.features --config $C/natural_en_de_frozen.yaml
  python -m ser.train --config $C/natural_en_de_frozen.yaml
  python -m ser.train --config $C/natural_en_de_partial.yaml
  python -m ser.train --config $C/natural_en_de_full.yaml
else
  echo "MSP-Podcast yok: natural_en_de eğitimleri erişim gelene kadar bekliyor (TRAINING_STATUS.md)."
fi
echo "Sonraki adım: doğrulama sonuçlarına göre model ailesini seçin, sonra:"
echo "  python -m ser.calibrate --run runs/v2/<profil>/<ad>/seed<N>"
echo "  python -m ser.evaluate  --run runs/v2/<profil>/<ad>/seed<N> --split test --negatives synthetic --latency 200"
