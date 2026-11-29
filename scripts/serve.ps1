param([string]$Run = "")
Set-Location (Join-Path $PSScriptRoot "..")
$py = ".\.venv\Scripts\python.exe"
if ($Run) { & $py -m ser.serve --run $Run } else { & $py ui/server.py }
