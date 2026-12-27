param(
    [string]$Python = '',
    [switch]$Background,
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not $Python) {
    $localPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $existingPython = 'C:\Users\a0909\source\repos\QPA\.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython) { $Python = $localPython }
    elseif (Test-Path -LiteralPath $existingPython) { $Python = $existingPython }
    else { throw 'Run the installation steps in README.md or supply -Python.' }
}
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HOME = Join-Path $PSScriptRoot 'runtime_cache'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$runDirectory = Join-Path $PSScriptRoot 'runs\full'
$pidFile = Join-Path $PSScriptRoot 'training_process.json'
if (Test-Path -LiteralPath $pidFile) {
    $previous = Get-Content -LiteralPath $pidFile -Raw | ConvertFrom-Json
    $running = Get-Process -Id $previous.pid -ErrorAction SilentlyContinue
    if ($running -and $running.StartTime.ToUniversalTime().ToString('o') -eq $previous.started_utc) {
        throw "Training is already running with PID $($previous.pid)."
    }
}
$arguments = @('-u', 'train.py', '--no-qpa', '--epochs', '3', '--rank', '4',
    '--dropout', '0.05', '--learning-rate', '1e-5', '--train-batch-size', '1',
    '--eval-batch-size', '2', '--seq-length', '512', '--seed', '2025',
    '--log-every', '100', '--output-dir', 'runs/full')
if ($Resume) { $arguments += @('--resume', 'runs/full/checkpoint_latest.pt') }
if ($Background) {
    $logName = if ($Resume) { 'resume' } else { 'training' }
    $process = Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $PSScriptRoot "$logName.log") -RedirectStandardError (Join-Path $PSScriptRoot "$logName.stderr.log")
    [ordered]@{ pid = $process.Id; started_utc = $process.StartTime.ToUniversalTime().ToString('o'); python = $Python; mode = 'plain_lora'; run_directory = $runDirectory; stdout = "$logName.log"; stderr = "$logName.stderr.log" } | ConvertTo-Json | Set-Content -LiteralPath $pidFile -Encoding UTF8
    Write-Output "Started plain LoRA training. PID: $($process.Id). Log: $PSScriptRoot\$logName.log"
} else {
    & $Python @arguments
    if ($LASTEXITCODE -ne 0) { throw "Training exited with code $LASTEXITCODE" }
}
