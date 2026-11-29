# Windows eşdeğeri (scripts/train_all.sh ile aynı adımlar).
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$py = ".\.venv\Scripts\python.exe"
$C = "configs/v2"
& $py -m ser.doctor --config "$C/natural_en_de.yaml" --gpu-test
if (-not (Test-Path pretrained/wavlm-large-hf/conversion.json)) { & $py src/convert_wavlm.py --download }
foreach ($p in @("smoke", "open_baseline")) {
  & $py -m ser.data download --config "$C/$p.yaml"
  if (-not (Test-Path "data/manifests/v2/$p/manifest.csv")) { & $py -m ser.data prepare --config "$C/$p.yaml" }
  & $py -m ser.data audit --config "$C/$p.yaml"
}
& $py -m ser.train --config "$C/smoke.yaml"
& $py -m ser.train --config "$C/smoke_full.yaml"
& $py -m ser.features --config "$C/open_baseline.yaml"
foreach ($c in @("open_baseline", "open_baseline_partial", "open_baseline_full")) { & $py -m ser.train --config "$C/$c.yaml" }
& $py -m ser.data status --config "$C/natural_en_de.yaml"
if (Test-Path data_external/msp_podcast/Labels) {
  if (-not (Test-Path data/manifests/v2/natural_en_de/manifest.csv)) { & $py -m ser.data prepare --config "$C/natural_en_de.yaml" }
  & $py -m ser.data audit --config "$C/natural_en_de.yaml"
  & $py -m ser.features --config "$C/natural_en_de_frozen.yaml"
  foreach ($c in @("natural_en_de_frozen", "natural_en_de_partial", "natural_en_de_full")) { & $py -m ser.train --config "$C/$c.yaml" }
} else { Write-Host "MSP-Podcast yok: natural_en_de bekliyor (TRAINING_STATUS.md)." }
