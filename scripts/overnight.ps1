# Overnight full-data runs (Checkpoint C follow-ups). Launch from the repo root:
#     powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1
# Dry run (only writes the .bat files): add -DryRun
# Starts three independent background lanes (each lane runs its steps in order) and returns.
# Each lane is a separate hidden cmd process, so closing the terminal does not stop it.
# Logs: logs\overnight_<lane>.log  (progress: Get-Content logs\overnight_A.log -Tail 5)
# Machine budget: 20 logical CPUs / 40 GB RAM. R1 (top-k tiers, n_jobs 6) may still be
# running; the lanes use 4 + 4 + 2 threads and roughly 8 + 10 + 5 GB at peak.
# Nothing here uploads to Kaggle and nothing overwrites data/processed (no "export" suite).

param([switch]$DryRun)   # -DryRun: write logs\overnight_*.bat but do not start them
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
New-Item -ItemType Directory -Force logs | Out-Null
$py = ".venv\Scripts\python.exe"
$r1Oof = "results/runs/20261205T113854Z_run_experiments_baselines/oof/lightgbm_tuned_u1_all_features.csv"

$lanes = [ordered]@{
    # Lane A (~5-6 h): U1 Kaggle test predictions + 3-seed bag (U5) through the FoldPipeline
    # path, with a parity check against R1's U1 OOF. Produces sub_lightgbm_tuned_u1_*.csv.
    "A" = @(
        "$py -m src.predict_kaggle_u1 --seeds 42 1 2 --n-jobs 4 --r1-oof $r1Oof"
    )
    # Lane B (~2-4 h): R2 prototype family + Missing-Aware kNN benchmark (official, full data).
    "B" = @(
        "$py -m src.run_experiments --sample-frac 1.0 --suites prototypes,knn --n-jobs 4"
    )
    # Lane C (~4-5 h): cheap reruns first, then H2 imbalance-vs-calibration on full data,
    # one outer fold per call (each fold ~40-60 min at n_jobs 2).
    "C" = @(
        "$py scripts/findings/s2_table_loo.py --sample-frac 0.2 --fold 1 --n-jobs 2",
        "$py scripts/findings/n3_hard_defaults.py --sample-frac 1.0 --fold 0",
        "$py scripts/findings/h2_imbalance_calibration.py --sample-frac 1.0 --fold 1 --n-jobs 2",
        "$py scripts/findings/h2_imbalance_calibration.py --sample-frac 1.0 --fold 2 --n-jobs 2",
        "$py scripts/findings/h2_imbalance_calibration.py --sample-frac 1.0 --fold 3 --n-jobs 2",
        "$py scripts/findings/h2_imbalance_calibration.py --sample-frac 1.0 --fold 4 --n-jobs 2",
        "$py scripts/findings/h2_imbalance_calibration.py --sample-frac 1.0 --fold 5 --n-jobs 2"
    )
}

foreach ($lane in $lanes.Keys) {
    $log = "logs\overnight_$lane.log"
    $lines = @("@echo off", "cd /d `"$repo`"", "set PYTHONIOENCODING=utf-8")
    $i = 0
    foreach ($step in $lanes[$lane]) {
        $i++
        $lines += "echo === START step $i %DATE% %TIME% :: $step >> $log"
        $lines += "$step >> $log 2>&1"
        $lines += "echo === END step $i %DATE% %TIME% exit=%ERRORLEVEL% >> $log"
    }
    $bat = "logs\overnight_$lane.bat"
    Set-Content -Path $bat -Value ($lines -join "`r`n") -Encoding ascii
    if ($DryRun) { Write-Host "Lane $lane written (dry run) -> $bat"; continue }
    Start-Process cmd.exe -WindowStyle Hidden -ArgumentList "/c", "`"$repo\$bat`""
    Write-Host "Lane $lane started -> $log"
}
Write-Host "Progress: Get-Content logs\overnight_A.log -Tail 5   (also _B, _C)"
Write-Host "Running python processes: Get-Process python"
