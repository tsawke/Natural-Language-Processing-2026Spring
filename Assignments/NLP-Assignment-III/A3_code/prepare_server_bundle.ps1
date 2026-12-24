param(
    [string]$BundleDir = ".\nlp-a3-work"
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$bundlePath = [System.IO.Path]::GetFullPath((Join-Path $scriptDir $BundleDir))
if (Test-Path $bundlePath) {
    Remove-Item -Recurse -Force $bundlePath
}

$dirs = @(
    $bundlePath,
    (Join-Path $bundlePath "a3_outputs"),
    (Join-Path $bundlePath "server_scripts")
)

foreach ($dir in $dirs) {
    New-Item -ItemType Directory -Force $dir | Out-Null
}

$filesToCopy = @(
    "A3_pretrain.pdf",
    "NLP-Assignment-III-CodeReport.md",
    "compare_tokenizers.py",
    "extract_wikizh.py",
    "run_pretrain.py",
    "train_tokenizer_from_scratch.py",
    "utils.py",
    "wiki_zh_2019.zip",
    "SERVER_RUN_A3.md",
    "SERVER_QUICKSTART_CLUSTER2.md",
    "run_extract_linux.sh",
    "run_pretrain_linux_1epoch.sh",
    "submit_a3_extract_cpu.sbatch",
    "submit_a3_extract_cluster1_cpu.sbatch",
    "submit_a3_probe_cluster1_a100.sbatch",
    "submit_a3_pretrain_cluster1_a100.sbatch",
    "submit_a3_pretrain_titan.sbatch"
)

foreach ($file in $filesToCopy) {
    Copy-Item -LiteralPath (Join-Path $scriptDir $file) -Destination $bundlePath -Force
}

$outputFilesToCopy = @(
    "a3_outputs\wikizh_tokenizer_bytelevel_52000.json",
    "a3_outputs\tokenizer_stats.json",
    "a3_outputs\extraction_summary.json"
)

foreach ($file in $outputFilesToCopy) {
    Copy-Item -LiteralPath (Join-Path $scriptDir $file) -Destination (Join-Path $bundlePath "a3_outputs") -Force
}

Write-Host "Server bundle prepared at: $bundlePath"
Write-Host "Suggested upload command:"
Write-Host "scp -O -P 10022 -r `"$bundlePath`" cseREDACTED@172.18.34.25:~/"
