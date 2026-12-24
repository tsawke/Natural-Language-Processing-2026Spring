param(
    [string]$Python = "python",
    [int]$BatchSize = 2,
    [Nullable[Double]]$TargetValLoss = $null,
    [switch]$FullEpochsOnly = $true,
    [string]$ResumeFrom = "",
    [switch]$ResumeLatest
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

New-Item -ItemType Directory -Force ".\a3_outputs\logs" | Out-Null
$outputDir = ".\a3_outputs\pretrain_full_bs$BatchSize"
$logPath = ".\a3_outputs\logs\pretrain_full_bs$BatchSize.log"
$resolvedResume = $null

if ($ResumeFrom) {
    $resolvedResume = $ResumeFrom
} elseif ($ResumeLatest) {
    $interruptedPath = Join-Path $outputDir "checkpoint_interrupted.pt"
    if (Test-Path $interruptedPath) {
        $resolvedResume = $interruptedPath
    } else {
        $latestStep = Get-ChildItem -Path $outputDir -Filter "checkpoint_step_*.pt" -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
        if ($latestStep) {
            $resolvedResume = $latestStep.FullName
        }
    }
}

Write-Host "Running full GPT pretraining with live output..." -ForegroundColor Cyan
Write-Host "Python: $Python"
Write-Host "BatchSize: $BatchSize"
Write-Host "TargetValLoss: $TargetValLoss"
Write-Host "FullEpochsOnly: $FullEpochsOnly"
Write-Host "OutputDir: $outputDir"
Write-Host "Log: $logPath"
Write-Host "ResumeFrom: $resolvedResume"

$argsList = @(
    "-u",
    ".\run_pretrain.py",
    "--data_file", ".\data\wiki_zh_extracted",
    "--tokenizer", ".\a3_outputs\wikizh_tokenizer_bytelevel_52000.json",
    "--vocab_size", "52000",
    "--output_dir", $outputDir,
    "--batch_size", "$BatchSize",
    "--n_epochs", "1",
    "--train_ratio", "0.9",
    "--lr", "1e-4",
    "--eval_freq", "500",
    "--eval_iter", "5",
    "--save_ckpt_freq", "5000",
    "--target_tokens", "100000000",
    "--num_workers", "0",
    "--log_interval", "50"
)

if ($FullEpochsOnly) {
    $argsList += "--full_epochs_only"
}

if ($null -ne $TargetValLoss) {
    $argsList += @("--target_val_loss", "$TargetValLoss")
}

if ($resolvedResume) {
    $argsList += @("--resume_from", "$resolvedResume")
    & $Python @argsList 2>&1 | Tee-Object -FilePath $logPath -Append
} else {
    & $Python @argsList 2>&1 | Tee-Object -FilePath $logPath
}
