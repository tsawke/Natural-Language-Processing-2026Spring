param(
    [string]$Python = "python",
    [int]$Threads = 4,
    [int]$SampleBytesPerFile = 131072
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

New-Item -ItemType Directory -Force ".\a3_outputs\logs" | Out-Null
$logPath = ".\a3_outputs\logs\tokenizer_full.log"

Write-Host "Running full tokenizer training with live output..." -ForegroundColor Cyan
Write-Host "Python: $Python"
Write-Host "Threads: $Threads"
Write-Host "SampleBytesPerFile: $SampleBytesPerFile"
Write-Host "Log: $logPath"

& $Python -u ".\train_tokenizer_from_scratch.py" `
    --input ".\data\wiki_zh_extracted" `
    --vocab_size 52000 `
    --pre_tokenizer ByteLevel `
    --backend files `
    --threads $Threads `
    --heartbeat_seconds 30 `
    --progress_every 25 `
    --feed_progress_every 25 `
    --sample_bytes_per_file $SampleBytesPerFile `
    --sample_output ".\a3_outputs\tokenizer_training_sample.txt" `
    --output ".\a3_outputs\wikizh_tokenizer_bytelevel_52000.json" `
    --stats_output ".\a3_outputs\tokenizer_stats.json" 2>&1 | Tee-Object $logPath
