# Run AFTER R2 (src.run_experiments prototypes,knn) has finished. From the repo root:
#     powershell -ExecutionPolicy Bypass -File scripts\after_r2.ps1
# Applies patches\dedupe_missing_flags.patch (opt-in --dedupe-missing flag, default OFF, so
# reported runs are unaffected), runs its tests, then starts U1 seed 42 with deduplicated
# is_missing flags in a hidden background lane (~3-4 h, 4 threads, peak about 8-14 GB).
# Outputs get a _dedupe suffix and never overwrite the reported U1 run. Nothing is uploaded.
param([switch]$DryRun)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
New-Item -ItemType Directory -Force logs | Out-Null
$py = ".venv\Scripts\python.exe"
$patch = "patches\dedupe_missing_flags.patch"
$r1Oof = "results/runs/20261205T113854Z_run_experiments_baselines/oof/lightgbm_tuned_u1_all_features.csv"

$busy = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" |
          Where-Object { $_.CommandLine -match "run_experiments" })
if ($busy.Count -gt 0) {
    Write-Host "R2 (src.run_experiments) is still running (PIDs: $($busy.ProcessId -join ', ')). Run this after it finishes."
    exit 1
}
if ($DryRun) { Write-Host "Dry run: R2 not running; would apply $patch, test, and launch."; exit 0 }

git apply --reverse --check $patch 2>$null
if ($LASTEXITCODE -eq 0) { Write-Host "Dedupe patch already applied." }
else {
    git apply $patch
    if ($LASTEXITCODE -ne 0) { Write-Host "git apply $patch failed; nothing started."; exit 1 }
    Write-Host "Applied $patch."
}
$env:PYTHONIOENCODING = "utf-8"
& $py -m pytest -q tests/test_dedupe_missing_flags.py tests/test_predict_kaggle_u1.py
if ($LASTEXITCODE -ne 0) { Write-Host "Dedupe tests failed; nothing started."; exit 1 }

$step = "$py -m src.predict_kaggle_u1 --seeds 42 --n-jobs 4 --dedupe-missing --r1-oof $r1Oof"
$log = "logs\after_r2_E.log"
$bat = "logs\after_r2_E.bat"
$lines = @("@echo off", "cd /d `"$repo`"", "set PYTHONIOENCODING=utf-8",
           "echo === START step 1 %DATE% %TIME% :: $step >> $log",
           "$step >> $log 2>&1",
           "echo === END step 1 %DATE% %TIME% exit=%ERRORLEVEL% >> $log")
Set-Content -Path $bat -Value ($lines -join "`r`n") -Encoding ascii
Start-Process cmd.exe -WindowStyle Hidden -ArgumentList "/c", "`"$repo\$bat`""
Write-Host "Started -> $log"
