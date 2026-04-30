$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$outDir = Join-Path $repo "Reasoning_Eval\results\deepseek_chat"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$log = Join-Path $outDir ("run_deepseek_chat_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
Set-Location -LiteralPath $repo

$pythonArgs = @(
    ".\Reasoning_Eval\eval_ds_parallel_4.py",
    "--test_data_paths",
    ".\test_prompt_formatted.json",
    ".\papers\home&kitchen\formatted\test_prompt_formatted.json",
    "--dataset_names",
    "amazon_electronics",
    "home_kitchen",
    "--model",
    "deepseek-chat",
    "--output_dir",
    ".\Reasoning_Eval\results\deepseek_chat",
    "--workers",
    "4",
    "--save_interval",
    "1",
    "--timeout",
    "60"
)

Write-Host "Running DeepSeek chat evaluation with 4 shard workers per dataset."
Write-Host "Log: $log"
Write-Host ""

& python -u @pythonArgs 2>&1 | Tee-Object -FilePath $log
