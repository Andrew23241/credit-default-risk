# Overnight run 2 (Checkpoint C completion + beyond-AUROC studies). Launch from the repo root:
#     powershell -ExecutionPolicy Bypass -File scripts\overnight2.ps1
# Dry run (writes logs\overnight2_*.bat, applies nothing, starts nothing): add -DryRun
#
# Runs ALONGSIDE R2 (src.run_experiments prototypes,knn), which is left running on purpose.
# Two hidden background lanes (closing the terminal does not stop them):
#   H  heavy queue, one big job at a time (6 then 4 threads, peak about 13 GB)
#   L  light queue, 2 threads, about 5 GB
# With R2 (4 threads, peak about 10 GB) that is at most 12 of 20 threads.
# The dedupe-flag U1 rerun touches src/preprocessing.py, so it waits for R2: scriptsfter_r2.ps1.
# Nothing uploads to Kaggle; nothing overwrites data/processed (no run_experiments here).

param([switch]$DryRun)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
New-Item -ItemType Directory -Force logs | Out-Null
$py = ".venv\Scripts\python.exe"
$r1Oof = "results/runs/20261205T113854Z_run_experiments_baselines/oof/lightgbm_tuned_u1_all_features.csv"
$patch = "patches\dedupe_missing_flags.patch"

$lanes = [ordered]@{
    # Lane H, heavy queue (one big job at a time, ~15 h in total; peak RAM about 13 GB):
    #   A  ablation_u1: does the prototype/class-geometry block help tuned U1?  ~8.5 h (7-10)
    #      (resumable: --resume results/runs/<run_id>_ablation_u1)
    #   B  learning curve (--reuse-full)                                        ~3 h
    #   FE5 leaky vs honest target encoding                                     ~2-2.5 h
    #   M2 imputation study, 20% (5 folds)                                      ~45 min
    "H" = @(
        "$py -m src.ablation_u1 --stages E3,E4,E5,G1 --seeds 42 --n-jobs 6",
        "$py scripts/findings/b_learning_curve.py --sample-frac 1.0 --folds 1,2,3,4,5 --n-jobs 4 --reuse-full",
        "$py scripts/findings/fe5_leaky_target_encoding.py --sample-frac 1.0 --n-jobs 4",
        "$py scripts/findings/m2_imputation.py --sample-frac 0.2 --fold 1 2 3 4 5 --n-jobs 2"
    )
    # Lane L, light queue (2 threads, about 5 GB): full 5-fold confirmations of the pilots,
    # each pooled across folds afterwards. S4 EBM, C7 stability, N1 missingness-only,
    # N2 top-k curve, C1 one-feature-per-cluster. About 8-12 h in total.
    "L" = @(
        "$py scripts/findings/run_fold_series.py --finding s4 --sample-frac 1.0 --folds 1 2 3 4 5 --n-jobs 2",
        "$py scripts/findings/pool_folds.py --finding s4",
        "$py scripts/findings/run_fold_series.py --finding c7 --sample-frac 1.0 --folds 1 2 3 4 5 --n-jobs 2",
        "$py scripts/findings/pool_folds.py --finding c7",
        "$py scripts/findings/run_fold_series.py --finding n1 --sample-frac 1.0 --folds 1 2 3 4 5 --n-jobs 2",
        "$py scripts/findings/pool_folds.py --finding n1",
        "$py scripts/findings/run_fold_series.py --finding n2 --sample-frac 1.0 --folds 1 2 3 4 5 --n-jobs 2",
        "$py scripts/findings/pool_folds.py --finding n2",
        "$py scripts/findings/run_fold_series.py --finding c1 --sample-frac 1.0 --folds 1 2 3 4 5 --n-jobs 2",
        "$py scripts/findings/pool_folds.py --finding c1"
    )
}
# Deferred until R2 has finished (the patch edits src/preprocessing.py, which R2's loky
# workers re-import): scriptsfter_r2.ps1 applies the dedupe patch, tests it and runs
# U1 seed 42 with --dedupe-missing (~3-4 h).

# --- Memory check (R2 keeps running alongside; it peaks at about 10 GB) -------------------
$freeGB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
$r2 = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" |
        Where-Object { $_.CommandLine -match "run_experiments" })
Write-Host "Free RAM: $freeGB GB. R2 running: $($r2.Count -gt 0)."
if ($freeGB -lt 20) {
    Write-Host "WARNING: lanes H + L need up to about 18 GB on top of what is in use now."
    Write-Host "Closing other large python programs (Get-Process python | Sort WorkingSet64 -Desc) gives more headroom."
}

# --- Launch the lanes -------------------------------------------------------------------
foreach ($lane in $lanes.Keys) {
    $log = "logs\overnight2_$lane.log"
    $lines = @("@echo off", "cd /d `"$repo`"", "set PYTHONIOENCODING=utf-8")
    $i = 0
    foreach ($step in $lanes[$lane]) {
        $i++
        $lines += "echo === START step $i %DATE% %TIME% :: $step >> $log"
        $lines += "$step >> $log 2>&1"
        $lines += "echo === END step $i %DATE% %TIME% exit=%ERRORLEVEL% >> $log"
    }
    $bat = "logs\overnight2_$lane.bat"
    Set-Content -Path $bat -Value ($lines -join "`r`n") -Encoding ascii
    if ($DryRun) { Write-Host "Lane $lane written (dry run) -> $bat"; continue }
    Start-Process cmd.exe -WindowStyle Hidden -ArgumentList "/c", "`"$repo\$bat`""
    Write-Host "Lane $lane started -> $log"
}
Write-Host "Progress: Get-Content logs\overnight2_H.log -Tail 5   (also _L)"
Write-Host "Running python processes: Get-Process python"
