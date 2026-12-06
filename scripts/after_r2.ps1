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

# Any python job of this repo (R2, overnight lanes, findings scripts) must have finished:
# the patch rewrites src/*.py, which running jobs' worker processes re-import from disk.
$busy = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" |
          Where-Object { $_.CommandLine -match '-m src\.|scripts[\\/](findings|pilots)' })
if ($busy.Count -gt 0) {
    Write-Host "Repo python jobs are still running (PIDs: $($busy.ProcessId -join ', ')):"
    $busy | ForEach-Object { Write-Host "  $($_.CommandLine)" }
    Write-Host "Run this script after all of them (R2 and overnight2 lanes) have finished."
    exit 1
}
if ($DryRun) {
    cmd /c "git apply --check $patch >nul 2>&1"; $ok = ($LASTEXITCODE -eq 0)
    cmd /c "git apply --reverse --check $patch >nul 2>&1"; $applied = ($LASTEXITCODE -eq 0)
    Write-Host "Dry run: no repo jobs running; patch applies cleanly: $ok; already applied: $applied."; exit 0
}

# git writes to stderr; in PowerShell 5.1 with ErrorActionPreference=Stop that would abort,
# so the git calls run through cmd and only the exit code is checked.
cmd /c "git apply --reverse --check $patch >nul 2>&1"
if ($LASTEXITCODE -eq 0) { Write-Host "Dedupe patch already applied." }
else {
    cmd /c "git apply --check $patch >nul 2>&1"
    if ($LASTEXITCODE -ne 0) { Write-Host "Patch $patch does not apply cleanly; nothing started."; exit 1 }
    cmd /c "git apply $patch 2>&1"
    if ($LASTEXITCODE -ne 0) { Write-Host "git apply $patch failed; nothing started."; exit 1 }
    Write-Host "Applied $patch. Commit it before relying on the run's provenance."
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
